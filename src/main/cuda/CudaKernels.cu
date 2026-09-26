extern "C" __global__ void sample_logits(
    unsigned cols,
    float temperature,
    unsigned topK,
    float topP,
    unsigned long long seed,
    unsigned long long counter,
    const float* logits,
    float* weights,
    int* selected,
    int* output
) {
    if (blockIdx.x != 0) return;

    __shared__ float reductionValue[256];
    __shared__ unsigned reductionIndex[256];
    unsigned tid = threadIdx.x;

    float localMax = -INFINITY;
    for (unsigned i = tid; i < cols; i += blockDim.x) {
        localMax = fmaxf(localMax, logits[i]);
    }
    reductionValue[tid] = localMax;
    reductionIndex[tid] = tid;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other = reductionValue[tid + stride];
            if (other > reductionValue[tid]) {
                reductionValue[tid] = other;
                reductionIndex[tid] = reductionIndex[tid + stride];
            }
        }
        __syncthreads();
    }

    float maxLogit = reductionValue[0];
    float localSum = 0.0f;
    for (unsigned i = tid; i < cols; i += blockDim.x) {
        float weight = exp2f((logits[i] - maxLogit) / temperature * 1.4426950216293335f);
        weights[i] = weight;
        localSum += weight;
    }

    reductionValue[tid] = localSum;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reductionValue[tid] += reductionValue[tid + stride];
        }
        __syncthreads();
    }

    float sum = reductionValue[0];
    if (!(sum > 0.0f) || !isfinite(sum)) {
        if (tid == 0) {
            unsigned best = 0;
            for (unsigned i = 1; i < cols; i++) {
                if (logits[i] > logits[best]) best = i;
            }
            *output = (int)best;
        }
        return;
    }

    unsigned limit = topK == 0 ? cols : (topK < cols ? topK : cols);
    unsigned int randomValue = (unsigned int)seed ^ (unsigned int)counter;
    randomValue ^= randomValue >> 16;
    randomValue *= 0x7feb352dU;
    randomValue ^= randomValue >> 15;
    randomValue *= 0x846ca68bU;
    randomValue ^= randomValue >> 16;
    float target = ((float)randomValue + 1.0f) * (1.0f / 4294967297.0f);

    if (topP >= 1.0f && topK == 0) {
        if (tid == 0) {
            float targetWeight = target * sum;
            float cumulativeWeight = 0.0f;
            for (unsigned i = 0; i < cols; i++) {
                cumulativeWeight += weights[i];
                if (targetWeight < cumulativeWeight) {
                    *output = (int)i;
                    return;
                }
            }
            *output = (int)(cols - 1);
        }
        return;
    }

    if (tid == 0) {
        float cumulative = 0.0f;
        unsigned selectedCount = 0;

        while (selectedCount < limit) {
            float bestWeight = -1.0f;
            unsigned bestIndex = 0;

            for (unsigned i = 0; i < cols; i++) {
                bool alreadySelected = false;
                for (unsigned j = 0; j < selectedCount; j++) {
                    if ((unsigned)selected[j] == i) {
                        alreadySelected = true;
                        break;
                    }
                }
                if (alreadySelected) continue;

                float weight = weights[i];
                if (weight > bestWeight ||
                        (weight == bestWeight && i < bestIndex)) {
                    bestWeight = weight;
                    bestIndex = i;
                }
            }

            selected[selectedCount++] = (int)bestIndex;
            cumulative += bestWeight / sum;

            if (cumulative >= topP) break;
        }

        float sampleTarget = target * cumulative;
        float probabilitySum = 0.0f;
        for (unsigned i = 0; i < selectedCount; i++) {
            unsigned index = (unsigned)selected[i];
            probabilitySum += weights[index] / sum;
            if (sampleTarget < probabilitySum) {
                *output = (int)index;
                return;
            }
        }
        *output = selected[selectedCount - 1];
    }
}

extern "C" __global__ void fused_cached_attention(
    unsigned cacheLength,
    unsigned headSize,
    float scale,
    const float* query,
    const float* keys,
    const float* values,
    float* output,
    unsigned outputOffset
){
    __shared__ float reduction[256];
    __shared__ float weights[256];
    unsigned tid = threadIdx.x;

    float localMax = -INFINITY;
    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        float dot = 0.0f;
        for (unsigned d = 0; d < headSize; d++) {
            dot += query[d] * keys[i * headSize + d];
        }
        localMax = fmaxf(localMax, dot * scale);
    }
    reduction[tid] = localMax;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
        }
        __syncthreads();
    }

    float maxScore = reduction[0];

    // Compute every attention score exactly once and keep the
    // unnormalized softmax weights in shared memory.
    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        float dot = 0.0f;
        for (unsigned d = 0; d < headSize; d++) {
            dot += query[d] * keys[i * headSize + d];
        }
        weights[i] = exp2f((dot * scale - maxScore) * 1.4426950216293335f);
    }
    __syncthreads();

    float localSum = 0.0f;
    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        localSum += weights[i];
    }
    reduction[tid] = localSum;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }

    float sum = reduction[0];
    for (unsigned d = tid; d < headSize; d += blockDim.x) {
        float weighted = 0.0f;
        for (unsigned i = 0; i < cacheLength; i++) {
            weighted += (weights[i] / sum) * values[i * headSize + d];
        }
        output[outputOffset + d] = weighted;
    }
}

extern "C" __global__ void fused_qkv_cached_attention(
    unsigned cacheLength,
    unsigned headSize,
    unsigned embeddingSize,
    unsigned headOffset,
    float scale,
    const float* qkv,
    float* keys,
    float* values,
    float* output,
    unsigned outputOffset
){
    __shared__ float reduction[256];
    __shared__ float weights[256];
    unsigned tid = threadIdx.x;

    const unsigned queryBase = headOffset;
    const unsigned keyBase = embeddingSize + headOffset;
    const unsigned valueBase = 2 * embeddingSize + headOffset;

    // Store the current token's K/V directly in the cache.
    for (unsigned d = tid; d < headSize; d += blockDim.x) {
        keys[(cacheLength - 1) * headSize + d] = qkv[keyBase + d];
        values[(cacheLength - 1) * headSize + d] = qkv[valueBase + d];
    }
    __syncthreads();

    float localMax = -INFINITY;
    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        float dot = 0.0f;
        for (unsigned d = 0; d < headSize; d++) {
            dot += qkv[queryBase + d] * keys[i * headSize + d];
        }
        localMax = fmaxf(localMax, dot * scale);
    }
    reduction[tid] = localMax;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
        }
        __syncthreads();
    }

    float maxScore = reduction[0];

    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        float dot = 0.0f;
        for (unsigned d = 0; d < headSize; d++) {
            dot += qkv[queryBase + d] * keys[i * headSize + d];
        }
        weights[i] = exp2f((dot * scale - maxScore) * 1.4426950216293335f);
    }
    __syncthreads();

    float localSum = 0.0f;
    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        localSum += weights[i];
    }
    reduction[tid] = localSum;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }

    float sum = reduction[0];
    for (unsigned d = tid; d < headSize; d += blockDim.x) {
        float weighted = 0.0f;
        for (unsigned i = 0; i < cacheLength; i++) {
            weighted += (weights[i] / sum) * values[i * headSize + d];
        }
        output[outputOffset + d] = weighted;
    }
}


extern "C" __global__ void fused_qkv_cached_multihead_attention(
    unsigned numHeads,
    unsigned cacheLength,
    unsigned headSize,
    unsigned embeddingSize,
    float scale,
    const float* qkv,
    float* keys,
    float* values,
    float* output
){
    __shared__ float reduction[256];
    __shared__ float weights[256];

    unsigned tid = threadIdx.x;
    unsigned head = blockIdx.x;
    if (head >= numHeads) return;

    unsigned headOffset = head * headSize;
    unsigned queryBase = headOffset;
    unsigned keyBase = embeddingSize + headOffset;
    unsigned valueBase = 2 * embeddingSize + headOffset;

    float* headKeys = keys + head * cacheLength * headSize;
    float* headValues = values + head * cacheLength * headSize;
    unsigned outputOffset = headOffset;

    for (unsigned d = tid; d < headSize; d += blockDim.x) {
        headKeys[(cacheLength - 1) * headSize + d] = qkv[keyBase + d];
        headValues[(cacheLength - 1) * headSize + d] = qkv[valueBase + d];
    }
    __syncthreads();

    float localMax = -INFINITY;
    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        float dot = 0.0f;
        for (unsigned d = 0; d < headSize; d++) {
            dot += qkv[queryBase + d] * headKeys[i * headSize + d];
        }
        localMax = fmaxf(localMax, dot * scale);
    }

    reduction[tid] = localMax;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
        }
        __syncthreads();
    }

    float maxScore = reduction[0];

    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        float dot = 0.0f;
        for (unsigned d = 0; d < headSize; d++) {
            dot += qkv[queryBase + d] * headKeys[i * headSize + d];
        }
        weights[i] = exp2f((dot * scale - maxScore) * 1.4426950216293335f);
    }
    __syncthreads();

    float localSum = 0.0f;
    for (unsigned i = tid; i < cacheLength; i += blockDim.x) {
        localSum += weights[i];
    }

    reduction[tid] = localSum;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }

    float sum = reduction[0];

    for (unsigned d = tid; d < headSize; d += blockDim.x) {
        float weighted = 0.0f;
        for (unsigned i = 0; i < cacheLength; i++) {
            weighted += (weights[i] / sum) * headValues[i * headSize + d];
        }
        output[outputOffset + d] = weighted;
    }
}


extern "C" __global__ void layernorm_linear(
    const float* input,
    const float* gamma,
    const float* beta,
    const float* weights,
    const float* bias,
    float* output,
    unsigned inputSize,
    unsigned outputSize,
    float epsilon
){
    __shared__ float reduction[256];
    __shared__ float normalized[256];

    unsigned tid = threadIdx.x;

    // One block handles one generation row. Compute mean once.
    float localSum = 0.0f;
    for (unsigned i = tid; i < inputSize; i += blockDim.x) {
        localSum += input[i];
    }
    reduction[tid] = localSum;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }

    float mean = reduction[0] / (float) inputSize;

    // Compute variance once using the same block reduction.
    float localVariance = 0.0f;
    for (unsigned i = tid; i < inputSize; i += blockDim.x) {
        float d = input[i] - mean;
        localVariance += d * d;
    }
    reduction[tid] = localVariance;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }

    float invStd = rsqrtf(reduction[0] / (float) inputSize + epsilon);

    // Materialize the normalized row once in shared memory. Every output
    // thread then reuses it for its column of the linear projection.
    for (unsigned i = tid; i < inputSize; i += blockDim.x) {
        normalized[i] = (input[i] - mean) * invStd * gamma[i] + beta[i];
    }
    __syncthreads();

    if (tid < outputSize) {
        float sum = bias[tid];
        for (unsigned i = 0; i < inputSize; i++) {
            sum += normalized[i] * weights[i * outputSize + tid];
        }
        output[tid] = sum;
    }
}

extern "C" __global__ void argmax_rows(unsigned rows,unsigned cols,const float* in,int* out){
    unsigned r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=rows)return;
    const float* p=in+r*cols; float best=p[0]; unsigned idx=0;
    for(unsigned c=1;c<cols;c++) if(p[c]>best){best=p[c];idx=c;} out[r]=idx;
}
extern "C" __global__ void transpose(unsigned rows,unsigned cols,const float* in,float* out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x,n=rows*cols;if(i>=n)return;
    unsigned r=i/cols,c=i%cols;out[c*rows+r]=in[r*cols+c];
}
extern "C" __global__ void softmax_rows(unsigned rows,unsigned cols,const float* in,float* out){
    unsigned r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=rows)return;const float* x=in+r*cols;float m=x[0];
    for(unsigned c=1;c<cols;c++)m=fmaxf(m,x[c]);float s=0;
    for(unsigned c=0;c<cols;c++){float e=exp2f((x[c]-m)*1.4426950216293335f);out[r*cols+c]=e;s+=e;}
    for(unsigned c=0;c<cols;c++)out[r*cols+c]/=s;
}
extern "C" __global__ void softmax_backward(unsigned rows,unsigned cols,const float* y,const float* g,float* out){
    unsigned r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=rows)return;const float* a=y+r*cols;const float* b=g+r*cols;float dot=0;
    for(unsigned c=0;c<cols;c++)dot+=a[c]*b[c];for(unsigned c=0;c<cols;c++)out[r*cols+c]=a[c]*(b[c]-dot);
}
extern "C" __global__ void sum_rows(unsigned rows,unsigned cols,const float* in,float* out){
    unsigned r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=rows)return;float s=0;for(unsigned c=0;c<cols;c++)s+=in[r*cols+c];out[r]=s;
}
extern "C" __global__ void sum_columns(unsigned rows,unsigned cols,const float* in,float* out){
    unsigned c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=cols)return;float s=0;for(unsigned r=0;r<rows;r++)s+=in[r*cols+c];out[c]=s;
}
extern "C" __global__ void add_bias(unsigned rows,unsigned cols,float* data,const float* bias){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*cols)return;data[i]+=bias[i%cols];
}
extern "C" __global__ void scale(unsigned n,float scalar,float* data){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)data[i]*=scalar;
}
extern "C" __global__ void binary_op(unsigned n,float* a,const float* b,unsigned op){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(op==0)a[i]+=b[i];else if(op==1)a[i]-=b[i];else if(op==2)a[i]*=b[i];
}
extern "C" __global__ void unary_op(unsigned n,float* data,unsigned op){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float x=data[i];
    if(op==0)data[i]=sqrtf(x);else if(op==1)data[i]=exp2f(x*1.4426950216293335f);else if(op==2)data[i]=log2f(x)*0.6931471824645996f;
}
extern "C" __global__ void gelu_forward(unsigned n,const float* in,float* out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float x=in[i];
    float t=0.044714998453855515f*x*x*x;float q=0.7978845834732056f*(x+t);float e=exp2f(q*2.885390043258667f);float tanh=(e-1.0f)/(e+1.0f);out[i]=0.5f*x*(1.0f+tanh);
}
extern "C" __global__ void gelu_backward(unsigned n,const float* in,const float* grad,float* out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float x=in[i],x2=x*x;
    float q=0.7978845834732056f*(x+0.044714998453855515f*x2*x);float e=exp2f(q*2.885390043258667f);float t=(e-1.0f)/(e+1.0f);
    float sech2=1.0f-t*t;float dt=0.7978845834732056f*(1.0f+3.0f*0.044714998453855515f*x2)*sech2;
    out[i]=grad[i]*0.5f*(1+t+x*dt);
}
extern "C" __global__ void cross_entropy_forward(unsigned rows,unsigned cols,const float* logits,const int* targets,float* losses){
    unsigned r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=rows)return;const float* x=logits+r*cols;float m=x[0];
    for(unsigned c=1;c<cols;c++)m=fmaxf(m,x[c]);float s=0;for(unsigned c=0;c<cols;c++)s+=exp2f((x[c]-m)*1.4426950216293335f);
    float logsum=log2f(s)*0.6931471824645996f+m;losses[r]=logsum-x[targets[r]];
}
extern "C" __global__ void cross_entropy_backward(unsigned rows,unsigned cols,const float* logits,const int* targets,float* grad){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*cols)return;unsigned r=i/cols,c=i%cols;const float* x=logits+r*cols;
    float m=x[0];for(unsigned j=1;j<cols;j++)m=fmaxf(m,x[j]);float s=0;for(unsigned j=0;j<cols;j++)s+=exp2f((x[j]-m)*1.4426950216293335f);
    float p=exp2f((x[c]-m)*1.4426950216293335f)/s;if(c==(unsigned)targets[r])p-=1.0f;grad[i]=p/rows;
}
extern "C" __global__ void adam_step(unsigned n,float lr,float beta1,float beta2,float eps,float corr1,float corr2,float* parameter,const float* gradient,float* first,float* second){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;float g=gradient[i];
    float m=(1-beta1)*g+beta1*first[i];float v=(1-beta2)*g*g+beta2*second[i];first[i]=m;second[i]=v;
    float mh=m/corr1,vh=v/corr2;parameter[i]-=lr*mh/(sqrtf(vh)+eps);
}
extern "C" __global__ void zero(unsigned n,float* data){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)data[i]=0;}
extern "C" __global__ void embedding_gather(unsigned tokens,unsigned dim,const int* ids,const float* weights,float* out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=tokens*dim)return;unsigned t=i/dim,d=i%dim;out[i]=weights[ids[t]*dim+d];
}
extern "C" __global__ void embedding_scatter_add(unsigned tokens,unsigned dim,unsigned vocab,const int* ids,const float* grad,float* out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=vocab*dim)return;unsigned v=i/dim,d=i%dim;float s=0;
    for(unsigned t=0;t<tokens;t++)if((unsigned)ids[t]==v)s+=grad[t*dim+d];out[i]=s;
}
extern "C" __global__ void copy_head(unsigned rows,unsigned headCols,unsigned outputCols,unsigned offset,const float* src,float* dst){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*headCols)return;unsigned r=i/headCols,c=i%headCols;dst[r*outputCols+offset+c]=src[i];
}
extern "C" __global__ void extract_head(unsigned rows,unsigned headCols,unsigned outputCols,unsigned offset,const float* src,float* dst){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*headCols)return;unsigned r=i/headCols,c=i%headCols;dst[i]=src[r*outputCols+offset+c];
}
extern "C" __global__ void copy_rows(unsigned rows,unsigned cols,const float* src,float* dst){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<rows*cols)dst[i]=src[i];
}
extern "C" __global__ void copy_row(unsigned cols,unsigned sourceRow,unsigned destinationRow,const float* src,float* dst){
    unsigned c=blockIdx.x*blockDim.x+threadIdx.x;if(c<cols)dst[destinationRow*cols+c]=src[sourceRow*cols+c];
}
extern "C" __global__ void copy_segment(unsigned count,unsigned sourceOffset,unsigned destinationOffset,const float* src,float* dst){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)dst[destinationOffset+i]=src[sourceOffset+i];
}
extern "C" __global__ void extract_columns(unsigned rows,unsigned sourceCols,unsigned count,unsigned sourceOffset,const float* src,float* dst){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*count)return;
    unsigned r=i/count,c=i%count;dst[i]=src[r*sourceCols+sourceOffset+c];
}
extern "C" __global__ void insert_columns(unsigned rows,unsigned destinationCols,unsigned count,unsigned destinationOffset,const float* src,float* dst){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*count)return;
    unsigned r=i/count,c=i%count;dst[r*destinationCols+destinationOffset+c]=src[i];
}
extern "C" __global__ void layernorm_forward(unsigned rows,unsigned cols,float eps,const float* input,const float* gamma,const float* beta,float* output){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x,n=rows*cols;if(i>=n)return;unsigned r=i/cols,c=i%cols;float mean=0;
    for(unsigned j=0;j<cols;j++)mean+=input[r*cols+j];mean/=cols;float var=0;for(unsigned j=0;j<cols;j++){float d=input[r*cols+j]-mean;var+=d*d;}var/=cols;
    output[i]=(input[i]-mean)/sqrtf(var+eps)*gamma[c]+beta[c];
}
extern "C" __global__ void layernorm_backward(unsigned rows,unsigned cols,float eps,const float* input,const float* gradient,const float* gamma,float* output){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x,n=rows*cols;if(i>=n)return;unsigned r=i/cols,c=i%cols;float mean=0;
    for(unsigned j=0;j<cols;j++)mean+=input[r*cols+j];mean/=cols;
    float variance=0;for(unsigned j=0;j<cols;j++){float difference=input[r*cols+j]-mean;variance+=difference*difference;}variance/=cols;
    float inverseStd=1.0f/sqrtf(variance+eps);
    float sumGradient=0,sumGradientTimesNormalized=0;
    for(unsigned j=0;j<cols;j++){float normalized=(input[r*cols+j]-mean)*inverseStd;float g=gradient[r*cols+j];float scaledGradient=g*gamma[j];sumGradient+=scaledGradient;sumGradientTimesNormalized+=scaledGradient*normalized;}
    float normalized=(input[i]-mean)*inverseStd;float scaledGradient=gradient[i]*gamma[c];
    float varianceFactor=1.0f-inverseStd*inverseStd*eps;float gradientValue=inverseStd*(scaledGradient-sumGradient/cols-normalized*sumGradientTimesNormalized*varianceFactor/cols);
    output[i]=gradientValue;
}
extern "C" __global__ void layernorm_param_grad(unsigned rows,unsigned cols,const float* input,const float* gradient,float* gammaGradient,float* betaGradient){
    unsigned c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=cols)return;float gg=0,bg=0;
    for(unsigned r=0;r<rows;r++){float mean=0;for(unsigned j=0;j<cols;j++)mean+=input[r*cols+j];mean/=cols;float var=0;for(unsigned j=0;j<cols;j++){float d=input[r*cols+j]-mean;var+=d*d;}var/=cols;float inv=1.0f/sqrtf(var+0.000009999999747378752f);float x=(input[r*cols+c]-mean)*inv;gg+=gradient[r*cols+c]*x;bg+=gradient[r*cols+c];}
    gammaGradient[c]=gg;betaGradient[c]=bg;
}

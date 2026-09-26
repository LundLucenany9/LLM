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

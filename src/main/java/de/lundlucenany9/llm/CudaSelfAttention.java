package de.lundlucenany9.llm;

public final class CudaSelfAttention implements AutoCloseable {
    private final int embeddingSize;
    private final CudaLinear queryProjection,keyProjection,valueProjection;


    public CudaSelfAttention(int embeddingSize) {
        SelfAttention source = new SelfAttention(embeddingSize);
        this.embeddingSize=embeddingSize;
        this.queryProjection=new CudaLinear(source.getQueryProjection());
        this.keyProjection=new CudaLinear(source.getKeyProjection());
        this.valueProjection=new CudaLinear(source.getValueProjection());
    }
    public CudaSelfAttention(SelfAttention source) {
        if(source==null)throw new IllegalArgumentException("SelfAttention must not be null");
        this.embeddingSize=source.getQueryProjection().getWeights().shape(1);
        this.queryProjection=new CudaLinear(source.getQueryProjection());
        this.keyProjection=new CudaLinear(source.getKeyProjection());
        this.valueProjection=new CudaLinear(source.getValueProjection());
    }
    public CudaTensor forward(CudaTensor input) {
        if(input==null||input.rank()!=2||input.shape(1)!=embeddingSize)throw new IllegalArgumentException("Input has incorrect shape");
        try(CudaTensor q=queryProjection.forward(input);CudaTensor k=keyProjection.forward(input);CudaTensor v=valueProjection.forward(input);
            CudaTensor weights=attentionWeights(q,k)){return weights.matmul(v);}
    }
    public CudaTensor computeAttentionWeights(CudaTensor input) {
        if(input==null||input.rank()!=2||input.shape(1)!=embeddingSize)throw new IllegalArgumentException("Input has incorrect shape");
        try(CudaTensor q=queryProjection.forward(input);CudaTensor k=keyProjection.forward(input)){return attentionWeights(q,k);}
    }
    public CudaTensor backward(CudaTensor input, CudaTensor outputGradient) {
        if(input==null||input.rank()!=2||input.shape(1)!=embeddingSize)throw new IllegalArgumentException("Input has incorrect shape");
        if(outputGradient==null||outputGradient.rank()!=2
                ||outputGradient.shape(0)!=input.shape(0)
                ||outputGradient.shape(1)!=embeddingSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }
        try(CudaTensor queries=queryProjection.forward(input);
            CudaTensor keys=keyProjection.forward(input);
            CudaTensor values=valueProjection.forward(input);
            CudaTensor keyTranspose=keys.transpose();
            CudaTensor scores=queries.matmul(keyTranspose);
            CudaTensor scaled=scores.multiply(1f/(float)Math.sqrt(embeddingSize));
            CudaTensor weights=scaled.softmax();
            CudaTensor weightsTranspose=weights.transpose();
            CudaTensor valuesTranspose=values.transpose();
            CudaTensor valueGradient=weightsTranspose.matmul(outputGradient);
            CudaTensor attentionWeightGradient=outputGradient.matmul(valuesTranspose);
            CudaTensor scoreGradient=CudaTensor.allocate(weights.shape())) {
            CudaKernels.softmaxBackward(weights.rawDevicePointer(), attentionWeightGradient.rawDevicePointer(),
                    scoreGradient.rawDevicePointer(), weights.shape(0), weights.shape(1));
            scoreGradient.scaleInPlace(1f/(float)Math.sqrt(embeddingSize));
            try(CudaTensor scoreGradientTranspose=scoreGradient.transpose();
                CudaTensor queryGradient=scoreGradient.matmul(keys);
                CudaTensor keyGradient=scoreGradientTranspose.matmul(queries);
                CudaTensor queryInputGradient=queryProjection.backward(input,queryGradient);
                CudaTensor keyInputGradient=keyProjection.backward(input,keyGradient);
                CudaTensor valueInputGradient=valueProjection.backward(input,valueGradient)) {
                return queryInputGradient.add(keyInputGradient).add(valueInputGradient);
            }
        }
    }
    public CudaTensor[] getParameters(){return new CudaTensor[]{queryProjection.getWeights(),queryProjection.getBias(),keyProjection.getWeights(),keyProjection.getBias(),valueProjection.getWeights(),valueProjection.getBias()};}
    public CudaTensor[] getParameterGradients(){return new CudaTensor[]{queryProjection.getWeightGradient(),queryProjection.getBiasGradient(),keyProjection.getWeightGradient(),keyProjection.getBiasGradient(),valueProjection.getWeightGradient(),valueProjection.getBiasGradient()};}
    private CudaTensor attentionWeights(CudaTensor q,CudaTensor k){try(CudaTensor kt=k.transpose();CudaTensor scores=q.matmul(kt);CudaTensor scaled=scores.multiply(1f/(float)Math.sqrt(embeddingSize))){return scaled.softmax();}}
    @Override public void close(){queryProjection.close();keyProjection.close();valueProjection.close();}
}
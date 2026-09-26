package de.lundlucenany9.llm;

public final class CudaLanguageModelHead implements AutoCloseable {
    private final CudaLinear projection;
    public CudaLanguageModelHead(int embeddingSize, int vocabularySize) {
        projection = new CudaLinear(new Linear(embeddingSize, vocabularySize));
    }
    public CudaLanguageModelHead(LanguageModelHead source) {
        if (source == null) throw new IllegalArgumentException("LanguageModelHead must not be null");
        projection = new CudaLinear(source.getProjection());
    }
    public CudaTensor forward(CudaTensor input) { return projection.forward(input); }
    void forwardInto(CudaTensor input, CudaTensor output) { projection.forwardInto(input, output); }
    public CudaTensor backward(CudaTensor input, CudaTensor outputGradient) { return projection.backward(input, outputGradient); }
    public CudaTensor[] getParameters() { return projection.getParameters(); }
    public CudaTensor getWeightGradient() { return projection.getWeightGradient(); }
    public CudaTensor getBiasGradient() { return projection.getBiasGradient(); }
    public CudaTensor getWeights() { return projection.getWeights(); }
    public CudaTensor getBias() { return projection.getBias(); }
    @Override public void close() { projection.close(); }
}
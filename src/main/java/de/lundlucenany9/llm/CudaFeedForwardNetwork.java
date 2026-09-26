package de.lundlucenany9.llm;

public final class CudaFeedForwardNetwork implements AutoCloseable {
    private final int embeddingSize;
    private final int hiddenSize;
    private final CudaLinear inputProjection;
    private final CudaLinear outputProjection;
    private boolean closed;

    public CudaFeedForwardNetwork(int embeddingSize, int hiddenSize) {
        if (embeddingSize <= 0 || hiddenSize <= 0) {
            throw new IllegalArgumentException("Layer sizes must be greater than zero");
        }
        this.embeddingSize = embeddingSize;
        this.hiddenSize = hiddenSize;
        FeedForwardNetwork source = new FeedForwardNetwork(embeddingSize, hiddenSize);
        this.inputProjection = createLinear(source.getInputProjection());
        this.outputProjection = createLinear(source.getOutputProjection());
    }

    public CudaFeedForwardNetwork(FeedForwardNetwork source) {
        if (source == null) throw new IllegalArgumentException("FeedForwardNetwork must not be null");
        this.embeddingSize = source.getParameters()[0].shape(0);
        this.hiddenSize = source.getParameters()[0].shape(1);
        this.inputProjection = createLinear(source.getInputProjection());
        this.outputProjection = createLinear(source.getOutputProjection());
    }

    public CudaTensor forward(CudaTensor input) {
        ensureOpen();
        validateInput(input);
        try (CudaTensor hidden = inputProjection.forward(input);
             CudaTensor activated = applyGelu(hidden)) {
            return outputProjection.forward(activated);
        }
    }

    void forwardInto(CudaTensor input, CudaTensor output, CudaTensor hidden, CudaTensor activated) {
        ensureOpen();
        validateInput(input);
        if (output == null || output.shape(0) != input.shape(0) || output.shape(1) != embeddingSize
                || hidden == null || hidden.shape(0) != input.shape(0) || hidden.shape(1) != hiddenSize
                || activated == null || !activated.hasSameShape(hidden)) {
            throw new IllegalArgumentException("Feed-forward workspace has incorrect shape");
        }
        inputProjection.forwardInto(input, hidden);
        CudaGelu.forwardInto(hidden, activated);
        outputProjection.forwardInto(activated, output);
    }

    public CudaTensor backward(CudaTensor input, CudaTensor outputGradient) {
        ensureOpen();
        validateInput(input);
        if (outputGradient == null || outputGradient.rank() != 2
                || outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }
        try (CudaTensor hidden = inputProjection.forward(input);
             CudaTensor activated = applyGelu(hidden);
             CudaTensor activatedGradient = outputProjection.backward(activated, outputGradient)) {
            CudaTensor hiddenGradient = CudaGelu.backward(hidden, activatedGradient);
            try {
                return inputProjection.backward(input, hiddenGradient);
            } finally {
                hiddenGradient.close();
            }
        }
    }

    public CudaTensor[] getParameters() {
        ensureOpen();
        return new CudaTensor[]{inputProjection.getWeights(), inputProjection.getBias(),
                outputProjection.getWeights(), outputProjection.getBias()};
    }

    public CudaTensor[] getParameterGradients() {
        ensureOpen();
        return new CudaTensor[]{inputProjection.getWeightGradient(), inputProjection.getBiasGradient(),
                outputProjection.getWeightGradient(), outputProjection.getBiasGradient()};
    }

    private CudaTensor applyGelu(CudaTensor input) {
        return CudaGelu.forward(input);
    }

    private static CudaLinear createLinear(Linear source) {
        return new CudaLinear(source);
    }

    private void validateInput(CudaTensor input) {
        if (input == null) throw new IllegalArgumentException("Input must not be null");
        if (input.rank() != 2) throw new IllegalArgumentException("Feed-forward input must be 2D");
        if (input.shape(1) != embeddingSize) throw new IllegalArgumentException("Input size does not match embedding size");
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("CudaFeedForwardNetwork is already closed");
    }

    @Override public void close() {
        if (closed) return;
        closed = true;
        inputProjection.close();
        outputProjection.close();
    }
}

package de.lundlucenany9.llm;

public final class CudaTransformerBlock implements AutoCloseable {
    private final int embeddingSize;
    private final CudaLayerNorm attentionNorm;
    private final CudaMultiHeadAttention attention;
    private final CudaLayerNorm feedForwardNorm;
    private final CudaFeedForwardNetwork feedForward;
    private CudaTensor cachedNormalizedInput;
    private CudaTensor cachedAttentionOutput;
    private CudaTensor cachedAfterAttention;
    private CudaTensor cachedNormalizedAttention;
    private CudaTensor cachedFeedForwardOutput;
    private CudaTensor cachedFeedForwardHidden;
    private CudaTensor cachedFeedForwardActivated;
    private boolean closed;

    public CudaTransformerBlock(int embeddingSize, int numHeads, int hiddenSize) {
        this.embeddingSize = embeddingSize;
        TransformerBlock source = new TransformerBlock(embeddingSize, numHeads, hiddenSize);
        this.attentionNorm = new CudaLayerNorm(source.getAttentionNorm());
        this.attention = new CudaMultiHeadAttention(source.getAttention());
        this.feedForwardNorm = new CudaLayerNorm(source.getFeedForwardNorm());
        this.feedForward = new CudaFeedForwardNetwork(source.getFeedForward());
    }

    public CudaTransformerBlock(TransformerBlock source) {
        if (source == null) throw new IllegalArgumentException("TransformerBlock must not be null");
        this.embeddingSize = source.getParameters()[0].shape(0);
        this.attentionNorm = new CudaLayerNorm(source.getAttentionNorm());
        this.attention = new CudaMultiHeadAttention(source.getAttention());
        this.feedForwardNorm = new CudaLayerNorm(source.getFeedForwardNorm());
        this.feedForward = new CudaFeedForwardNetwork(source.getFeedForward());
    }

    public CudaTensor forward(CudaTensor input) {
        ensureOpen();
        validateInput(input);

        try (CudaTensor normalizedInput = attentionNorm.forward(input);
             CudaTensor attentionOutput = attention.forward(normalizedInput);
             CudaTensor afterAttention = input.add(attentionOutput);
             CudaTensor normalizedAttention = feedForwardNorm.forward(afterAttention);
             CudaTensor feedForwardOutput = feedForward.forward(normalizedAttention)) {
            return afterAttention.add(feedForwardOutput);
        }
    }

    public void startGenerationCache(int maxSequenceLength) {
        ensureOpen();
        attention.startGenerationCache(maxSequenceLength);
        clearWorkspaces();
        cachedNormalizedInput = CudaTensor.allocate(1, embeddingSize);
        cachedAttentionOutput = CudaTensor.allocate(1, embeddingSize);
        cachedAfterAttention = CudaTensor.allocate(1, embeddingSize);
        cachedNormalizedAttention = CudaTensor.allocate(1, embeddingSize);
        cachedFeedForwardOutput = CudaTensor.allocate(1, embeddingSize);
        cachedFeedForwardHidden = CudaTensor.allocate(1, feedForward.getParameters()[0].shape(1));
        cachedFeedForwardActivated = CudaTensor.allocate(1, feedForward.getParameters()[0].shape(1));
    }

    public void clearGenerationCache() {
        ensureOpen();
        attention.clearGenerationCache();
        clearWorkspaces();
    }

    public CudaTensor forwardWithCache(CudaTensor input, int position) { return forwardWithCacheOptimized(input, position); }

    void forwardWithCacheInto(CudaTensor input, int position) {
        forwardWithCacheOptimizedInPlace(input, position);
    }

    CudaTensor generationOutput() {
        ensureOpen();
        if (cachedAfterAttention == null) throw new IllegalStateException("Generation cache workspaces are not initialized");
        return cachedAfterAttention;
    }

    public CudaTensor forwardWithCacheLegacy(CudaTensor input, int position) {
        ensureOpen();
        validateInput(input);
        if (input.shape(0) != 1) {
            throw new IllegalArgumentException("Cached transformer block requires exactly one input row");
        }

        try (CudaTensor normalizedInput = attentionNorm.forward(input);
             CudaTensor attentionOutput = attention.forwardWithCache(normalizedInput, position);
             CudaTensor afterAttention = input.add(attentionOutput);
             CudaTensor normalizedAttention = feedForwardNorm.forward(afterAttention);
             CudaTensor feedForwardOutput = feedForward.forward(normalizedAttention)) {
            return afterAttention.add(feedForwardOutput);
        }
    }

    long[] profileGenerationForward(CudaTensor input, int position) {
        ensureOpen();
        validateInput(input);
        if (input.shape(0) != 1) throw new IllegalArgumentException("Cached transformer block requires exactly one input row");
        if (cachedNormalizedInput == null) throw new IllegalStateException("Generation cache workspaces are not initialized");

        long[] nanos = new long[6];
        long start;
        start = System.nanoTime();
        attentionNorm.forwardInto(input, cachedNormalizedInput);
        CudaKernels.synchronize();
        nanos[0] = System.nanoTime() - start;

        start = System.nanoTime();
        attention.forwardWithCacheInto(cachedNormalizedInput, position, cachedAttentionOutput);
        CudaKernels.synchronize();
        nanos[1] = System.nanoTime() - start;

        start = System.nanoTime();
        cachedAfterAttention.copyFrom(input);
        cachedAfterAttention.addInPlace(cachedAttentionOutput);
        CudaKernels.synchronize();
        nanos[2] = System.nanoTime() - start;

        start = System.nanoTime();
        feedForwardNorm.forwardInto(cachedAfterAttention, cachedNormalizedAttention);
        CudaKernels.synchronize();
        nanos[3] = System.nanoTime() - start;

        start = System.nanoTime();
        feedForward.forwardInto(cachedNormalizedAttention, cachedFeedForwardOutput, cachedFeedForwardHidden, cachedFeedForwardActivated);
        CudaKernels.synchronize();
        nanos[4] = System.nanoTime() - start;

        start = System.nanoTime();
        cachedAfterAttention.addInPlace(cachedFeedForwardOutput);
        CudaKernels.synchronize();
        nanos[5] = System.nanoTime() - start;
        return nanos;
    }

    public CudaTensor forwardWithCacheOptimized(CudaTensor input, int position) {
        forwardWithCacheOptimizedInPlace(input, position);
        return cachedAfterAttention.copy();
    }

    private void forwardWithCacheOptimizedInPlace(CudaTensor input, int position) {
        ensureOpen();
        validateInput(input);
        if (input.shape(0) != 1) throw new IllegalArgumentException("Cached transformer block requires exactly one input row");
        if (cachedNormalizedInput == null) throw new IllegalStateException("Generation cache workspaces are not initialized");
        attention.forwardWithCacheFusedNorm(input, attentionNorm, position, cachedAttentionOutput);
        cachedAfterAttention.copyFrom(input);
        cachedAfterAttention.addInPlace(cachedAttentionOutput);
        feedForwardNorm.forwardInto(cachedAfterAttention, cachedNormalizedAttention);
        feedForward.forwardInto(cachedNormalizedAttention, cachedFeedForwardOutput, cachedFeedForwardHidden, cachedFeedForwardActivated);
        cachedAfterAttention.addInPlace(cachedFeedForwardOutput);
    }

    public CudaTensor backward(CudaTensor input, CudaTensor outputGradient) {
        ensureOpen();
        validateInput(input);

        if (outputGradient == null || !outputGradient.hasSameShape(input)) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        // Rebuild the forward intermediates on CUDA. This mirrors the CPU
        // backward graph exactly while keeping the actual differentiation on
        // the GPU.
        try (CudaTensor normalizedInput = attentionNorm.forward(input);
             CudaTensor attentionOutput = attention.forward(normalizedInput);
             CudaTensor afterAttention = input.add(attentionOutput);
             CudaTensor normalizedAttention = feedForwardNorm.forward(afterAttention);
             CudaTensor feedForwardOutput = feedForward.forward(normalizedAttention);

             CudaTensor afterAttentionGradient =
                     feedForward.backward(normalizedAttention, outputGradient);
             CudaTensor feedForwardNormGradient =
                     feedForwardNorm.backward(afterAttention, afterAttentionGradient);
             CudaTensor attentionOutputGradient =
                     outputGradient.add(feedForwardNormGradient);
             CudaTensor normalizedInputGradient =
                     attention.backward(normalizedInput, attentionOutputGradient);
             CudaTensor inputFromAttentionNorm =
                     attentionNorm.backward(input, normalizedInputGradient)) {

            // The first residual connection contributes the output gradient
            // directly to the block input.
            return attentionOutputGradient.add(inputFromAttentionNorm);
        }
    }

    public CudaTensor[] getParameters() {
        ensureOpen();
        CudaTensor[] a = attentionNormParameters();
        CudaTensor[] b = attention.getParameters();
        CudaTensor[] c = feedForwardNormParameters();
        CudaTensor[] d = feedForward.getParameters();
        CudaTensor[] result = new CudaTensor[a.length + b.length + c.length + d.length];
        int i = 0;
        for (CudaTensor x : a) result[i++] = x;
        for (CudaTensor x : b) result[i++] = x;
        for (CudaTensor x : c) result[i++] = x;
        for (CudaTensor x : d) result[i++] = x;
        return result;
    }

    public CudaTensor[] getParameterGradients() {
        ensureOpen();
        CudaTensor[] a = attentionNormGradients();
        CudaTensor[] b = attention.getParameterGradients();
        CudaTensor[] c = feedForwardNormGradients();
        CudaTensor[] d = feedForward.getParameterGradients();
        CudaTensor[] result = new CudaTensor[a.length + b.length + c.length + d.length];
        int i = 0;
        for (CudaTensor x : a) result[i++] = x;
        for (CudaTensor x : b) result[i++] = x;
        for (CudaTensor x : c) result[i++] = x;
        for (CudaTensor x : d) result[i++] = x;
        return result;
    }

    private CudaTensor[] attentionNormParameters() {
        return new CudaTensor[]{attentionNorm.getGamma(), attentionNorm.getBeta()};
    }

    private CudaTensor[] feedForwardNormParameters() {
        return new CudaTensor[]{feedForwardNorm.getGamma(), feedForwardNorm.getBeta()};
    }

    private CudaTensor[] attentionNormGradients() {
        return new CudaTensor[]{attentionNorm.getGammaGradient(), attentionNorm.getBetaGradient()};
    }

    private CudaTensor[] feedForwardNormGradients() {
        return new CudaTensor[]{feedForwardNorm.getGammaGradient(), feedForwardNorm.getBetaGradient()};
    }

    private void clearWorkspaces() {
        if (cachedNormalizedInput != null) { cachedNormalizedInput.close(); cachedNormalizedInput = null; }
        if (cachedAttentionOutput != null) { cachedAttentionOutput.close(); cachedAttentionOutput = null; }
        if (cachedAfterAttention != null) { cachedAfterAttention.close(); cachedAfterAttention = null; }
        if (cachedNormalizedAttention != null) { cachedNormalizedAttention.close(); cachedNormalizedAttention = null; }
        if (cachedFeedForwardOutput != null) { cachedFeedForwardOutput.close(); cachedFeedForwardOutput = null; }
        if (cachedFeedForwardHidden != null) { cachedFeedForwardHidden.close(); cachedFeedForwardHidden = null; }
        if (cachedFeedForwardActivated != null) { cachedFeedForwardActivated.close(); cachedFeedForwardActivated = null; }
    }

    private void validateInput(CudaTensor input) {
        if (input == null) throw new IllegalArgumentException("Input must not be null");
        if (input.rank() != 2) throw new IllegalArgumentException("Transformer block input must be 2D");
        if (input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Input size does not match embedding size");
        }
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("CudaTransformerBlock is already closed");
    }

    @Override public void close() {
        if (closed) return;
        closed = true;
        attentionNorm.close();
        attention.close();
        clearWorkspaces();
        feedForwardNorm.close();
        feedForward.close();
    }
}
package de.lundlucenany9.llm;

public final class CudaLanguageModel implements AutoCloseable {
    private final CudaEmbedding embedding;
    private final CudaPositionalEncoding positionalEncoding;
    private final CudaTransformerBlock[] transformerBlocks;
    private final CudaLanguageModelHead languageModelHead;
    private final int vocabularySize;
    private final int maxSequenceLength;
    private CudaTensor[] accumulatedParameterGradients;
    private CudaTensor generationEmbedding;
    private CudaTensor generationPositioned;
    private boolean closed;

    public CudaLanguageModel(
            int vocabularySize,
            int embeddingSize,
            int numHeads,
            int hiddenSize,
            int numLayers,
            int maxSequenceLength
    ) {
        this(new LanguageModel(
                vocabularySize,
                embeddingSize,
                numHeads,
                hiddenSize,
                numLayers,
                maxSequenceLength
        ));
    }

    public CudaLanguageModel(LanguageModel source) {
        if (source == null) {
            throw new IllegalArgumentException("LanguageModel must not be null");
        }

        this.vocabularySize = source.getVocabularySize();
        this.maxSequenceLength = source.getMaxSequenceLength();

        this.embedding = new CudaEmbedding(source.getEmbedding());
        this.positionalEncoding = new CudaPositionalEncoding(source.getPositionalEncoding());

        TransformerBlock[] sourceBlocks = source.getTransformerBlocks();
        this.transformerBlocks = new CudaTransformerBlock[sourceBlocks.length];
        for (int i = 0; i < sourceBlocks.length; i++) {
            this.transformerBlocks[i] = new CudaTransformerBlock(sourceBlocks[i]);
        }

        this.languageModelHead = new CudaLanguageModelHead(source.getLanguageModelHead());
    }

    public CudaTensor forward(int[] tokenIds) {
        ensureOpen();
        validateTokenIds(tokenIds);

        CudaTensor hidden = embedding.forward(tokenIds);

        try {
            CudaTensor positioned = positionalEncoding.forward(hidden);
            hidden.close();
            hidden = positioned;

            for (CudaTransformerBlock transformerBlock : transformerBlocks) {
                CudaTensor next = transformerBlock.forward(hidden);
                hidden.close();
                hidden = next;
            }

            CudaTensor logits = languageModelHead.forward(hidden);
            hidden.close();
            return logits;
        } catch (RuntimeException | Error e) {
            hidden.close();
            throw e;
        }
    }

    public void startGenerationCache() {
        ensureOpen();
        for (CudaTransformerBlock block : transformerBlocks) {
            block.startGenerationCache(maxSequenceLength);
        }
        if (generationEmbedding == null) generationEmbedding = CudaTensor.allocate(1, embedding.getWeights().shape(1));
        if (generationPositioned == null) generationPositioned = CudaTensor.allocate(1, embedding.getWeights().shape(1));
    }

    public CudaTensor forwardNextToken(int tokenId, int position) {
        ensureOpen();
        if (tokenId < 0 || tokenId >= vocabularySize) {
            throw new IllegalArgumentException("Token ID is outside the vocabulary");
        }
        if (position < 0 || position >= maxSequenceLength) {
            throw new IllegalArgumentException("Generation position is outside the maximum sequence length");
        }

        CudaTensor hidden = embedding.forward(new int[]{tokenId});
        try {
            CudaTensor positioned = positionalEncoding.forwardAt(hidden, position);
            hidden.close();
            hidden = positioned;

            for (CudaTransformerBlock block : transformerBlocks) {
                CudaTensor next = block.forwardWithCache(hidden, position);
                hidden.close();
                hidden = next;
            }

            CudaTensor logits = languageModelHead.forward(hidden);
            hidden.close();
            return logits;
        } catch (RuntimeException | Error e) {
            hidden.close();
            throw e;
        }
    }

    public void clearGenerationCache() {
        ensureOpen();
        for (CudaTransformerBlock block : transformerBlocks) {
            block.clearGenerationCache();
        }
        if (generationEmbedding != null) generationEmbedding.close();
        if (generationPositioned != null) generationPositioned.close();
        generationEmbedding = null;
        generationPositioned = null;
    }

    CudaTensor forwardNextTokenDevice(jcuda.driver.CUdeviceptr tokenId, int position) {
        CudaTensor logits = CudaTensor.allocate(1, vocabularySize);
        try {
            forwardNextTokenDeviceInto(tokenId, position, logits);
            return logits;
        } catch (RuntimeException | Error e) {
            logits.close();
            throw e;
        }
    }

    void forwardNextTokenDeviceInto(jcuda.driver.CUdeviceptr tokenId, int position, CudaTensor logits) {
        ensureOpen();
        if (tokenId == null) {
            throw new IllegalArgumentException("Token device pointer must not be null");
        }
        if (position < 0 || position >= maxSequenceLength) {
            throw new IllegalArgumentException("Generation position is outside the maximum sequence length");
        }

        if (logits == null || logits.rank() != 2
                || logits.shape(0) != 1 || logits.shape(1) != vocabularySize) {
            throw new IllegalArgumentException("Logits output has incorrect shape");
        }

        if (generationEmbedding == null || generationPositioned == null) {
            throw new IllegalStateException("Generation cache is not initialized");
        }
        embedding.forwardDeviceInto(tokenId, 1, generationEmbedding);
        positionalEncoding.forwardAtInto(generationEmbedding, position, generationPositioned);
        CudaTensor hidden = generationPositioned;
        for (CudaTransformerBlock block : transformerBlocks) {
            block.forwardWithCacheInto(hidden, position);
            hidden = block.generationOutput();
        }
        languageModelHead.forwardInto(hidden, logits);
    }

    long[] profileGenerationToken(jcuda.driver.CUdeviceptr tokenId, int position) {
        ensureOpen();
        if (tokenId == null) {
            throw new IllegalArgumentException("Token device pointer must not be null");
        }
        if (position < 0 || position >= maxSequenceLength) {
            throw new IllegalArgumentException("Generation position is outside the maximum sequence length");
        }
        if (generationEmbedding == null || generationPositioned == null) {
            throw new IllegalStateException("Generation cache is not initialized");
        }

        long[] timings = new long[3 + transformerBlocks.length * 6];
        int index = 0;
        long start;

        start = System.nanoTime();
        embedding.forwardDeviceInto(tokenId, 1, generationEmbedding);
        CudaKernels.synchronize();
        timings[index++] = System.nanoTime() - start;

        start = System.nanoTime();
        positionalEncoding.forwardAtInto(generationEmbedding, position, generationPositioned);
        CudaKernels.synchronize();
        timings[index++] = System.nanoTime() - start;

        CudaTensor hidden = generationPositioned;
        for (CudaTransformerBlock block : transformerBlocks) {
            long[] blockTimings = block.profileGenerationForward(hidden, position);
            System.arraycopy(blockTimings, 0, timings, index, blockTimings.length);
            index += blockTimings.length;
            hidden = block.generationOutput();
        }

        start = System.nanoTime();
        try (CudaTensor profileLogits = CudaTensor.allocate(1, vocabularySize)) {
            languageModelHead.forwardInto(hidden, profileLogits);
            CudaKernels.synchronize();
        }
        timings[index] = System.nanoTime() - start;
        return timings;
    }

    public CudaTensor backward(int[] tokenIds, CudaTensor outputGradient) {
        ensureOpen();
        validateTokenIds(tokenIds);

        if (outputGradient == null
                || outputGradient.rank() != 2
                || outputGradient.shape(0) != tokenIds.length
                || outputGradient.shape(1) != vocabularySize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        CudaTensor hidden = embedding.forward(tokenIds);
        CudaTensor gradient = null;
        CudaTensor[] blockInputs = new CudaTensor[transformerBlocks.length];

        try {
            CudaTensor positioned = positionalEncoding.forward(hidden);
            hidden.close();
            hidden = positioned;

            for (int i = 0; i < transformerBlocks.length; i++) {
                blockInputs[i] = hidden;
                hidden = transformerBlocks[i].forward(hidden);
            }

            gradient = languageModelHead.backward(hidden, outputGradient);
            hidden.close();
            hidden = null;

            for (int i = transformerBlocks.length - 1; i >= 0; i--) {
                CudaTensor nextGradient = transformerBlocks[i].backward(blockInputs[i], gradient);
                gradient.close();
                gradient = nextGradient;
            }

            CudaTensor positionalGradient = positionalEncoding.backward(gradient);
            gradient.close();
            gradient = positionalGradient;

            CudaTensor embeddingGradient = embedding.backward(tokenIds, gradient);
            gradient.close();
            gradient = null;

            accumulateParameterGradients();
            return embeddingGradient;
        } catch (RuntimeException | Error e) {
            if (hidden != null) {
                hidden.close();
            }
            throw e;
        } finally {
            if (gradient != null) {
                gradient.close();
            }
            for (CudaTensor blockInput : blockInputs) {
                if (blockInput != null) {
                    blockInput.close();
                }
            }
        }
    }

    public CudaTensor[] getParameters() {
        ensureOpen();
        int total = 1 + languageModelHead.getParameters().length;
        CudaTensor[][] blockParameters = new CudaTensor[transformerBlocks.length][];
        for (int i = 0; i < transformerBlocks.length; i++) {
            blockParameters[i] = transformerBlocks[i].getParameters();
            total += blockParameters[i].length;
        }
        CudaTensor[] parameters = new CudaTensor[total];
        int index = 0;
        parameters[index++] = embedding.getWeights();
        for (CudaTensor[] block : blockParameters) for (CudaTensor parameter : block) parameters[index++] = parameter;
        for (CudaTensor parameter : languageModelHead.getParameters()) parameters[index++] = parameter;
        return parameters;
    }

    public CudaTensor[] getParameterGradients() {
        ensureOpen();
        if (accumulatedParameterGradients == null) {
            throw new IllegalStateException("No parameter gradients have been calculated yet");
        }
        return accumulatedParameterGradients.clone();
    }

    public void zeroGradients() {
        ensureOpen();
        if (accumulatedParameterGradients == null) return;
        for (CudaTensor gradient : accumulatedParameterGradients) CudaKernels.zero(gradient.rawDevicePointer(), gradient.size());
    }

    private CudaTensor[] getCurrentParameterGradients() {
        int total = 1 + 2;
        for (CudaTransformerBlock block : transformerBlocks) total += block.getParameterGradients().length;
        CudaTensor[] gradients = new CudaTensor[total];
        int index = 0;
        gradients[index++] = embedding.getWeightGradient();
        for (CudaTransformerBlock block : transformerBlocks) {
            for (CudaTensor gradient : block.getParameterGradients()) gradients[index++] = gradient;
        }
        gradients[index++] = languageModelHead.getWeightGradient();
        gradients[index] = languageModelHead.getBiasGradient();
        return gradients;
    }

    private void accumulateParameterGradients() {
        CudaTensor[] current = getCurrentParameterGradients();
        if (accumulatedParameterGradients == null) {
            accumulatedParameterGradients = new CudaTensor[current.length];
            for (int i = 0; i < current.length; i++) accumulatedParameterGradients[i] = current[i].copy();
            return;
        }
        for (int i = 0; i < current.length; i++) {
            CudaTensor sum = accumulatedParameterGradients[i].add(current[i]);
            accumulatedParameterGradients[i].close();
            accumulatedParameterGradients[i] = sum;
        }
    }

    public int getMaxSequenceLength() {
        ensureOpen();
        return maxSequenceLength;
    }

    public CudaEmbedding getEmbedding() {
        ensureOpen();
        return embedding;
    }

    public CudaPositionalEncoding getPositionalEncoding() {
        ensureOpen();
        return positionalEncoding;
    }

    public CudaTransformerBlock[] getTransformerBlocks() {
        ensureOpen();
        return transformerBlocks.clone();
    }

    public CudaLanguageModelHead getLanguageModelHead() {
        ensureOpen();
        return languageModelHead;
    }

    public int getVocabularySize() {
        ensureOpen();
        return vocabularySize;
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }

        closed = true;
        languageModelHead.close();

        for (CudaTransformerBlock transformerBlock : transformerBlocks) {
            transformerBlock.close();
        }

        if (generationEmbedding != null) generationEmbedding.close();
        if (generationPositioned != null) generationPositioned.close();
        generationEmbedding = null;
        generationPositioned = null;

        positionalEncoding.close();
        embedding.close();

        if (accumulatedParameterGradients != null) {
            for (CudaTensor gradient : accumulatedParameterGradients) {
                gradient.close();
            }
            accumulatedParameterGradients = null;
        }
    }

    private void validateTokenIds(int[] tokenIds) {
        if (tokenIds == null || tokenIds.length == 0) {
            throw new IllegalArgumentException("Token IDs must not be empty");
        }

        if (tokenIds.length > maxSequenceLength) {
            throw new IllegalArgumentException(
                    "Sequence is longer than the maximum sequence length"
            );
        }

        for (int tokenId : tokenIds) {
            if (tokenId < 0 || tokenId >= vocabularySize) {
                throw new IllegalArgumentException(
                        "Token ID is outside the vocabulary"
                );
            }
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("CudaLanguageModel is already closed");
        }
    }
}
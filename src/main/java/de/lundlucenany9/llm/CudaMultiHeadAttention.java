package de.lundlucenany9.llm;

public final class CudaMultiHeadAttention implements AutoCloseable {
    private final int embeddingSize;
    private final int numHeads;
    private final int headSize;
    private final CudaLinear[] queryProjections;
    private final CudaLinear[] keyProjections;
    private final CudaLinear[] valueProjections;
    private final CudaLinear outputProjection;

    private CudaTensor cachedCausalMask;
    private int cachedCausalMaskLength;
    private CudaTensor[] cachedKeys;
    private CudaTensor[] cachedValues;
    private CudaTensor[] cachedQueries;
    private CudaTensor[] cachedProjectedKeys;
    private CudaTensor[] cachedProjectedValues;
    private CudaTensor[] cachedHeadOutputs;
    private CudaTensor cachedConcatenated;
    private CudaTensor cachedScores;
    private int cacheMaxSequenceLength;
    private boolean cacheActive;
    private boolean closed;

    public CudaMultiHeadAttention(int embeddingSize, int numHeads) {
        if (embeddingSize <= 0) {
            throw new IllegalArgumentException("Embedding size must be greater than zero");
        }
        if (numHeads <= 0) {
            throw new IllegalArgumentException("Number of heads must be greater than zero");
        }
        if (embeddingSize % numHeads != 0) {
            throw new IllegalArgumentException("Embedding size must be divisible by number of heads");
        }

        this.embeddingSize = embeddingSize;
        this.numHeads = numHeads;
        MultiHeadAttention source = new MultiHeadAttention(embeddingSize, numHeads);
        this.headSize = embeddingSize / numHeads;

        queryProjections = new CudaLinear[numHeads];
        keyProjections = new CudaLinear[numHeads];
        valueProjections = new CudaLinear[numHeads];

        for (int head = 0; head < numHeads; head++) {
            queryProjections[head] = new CudaLinear(embeddingSize, headSize);
            keyProjections[head] = new CudaLinear(embeddingSize, headSize);
            valueProjections[head] = new CudaLinear(embeddingSize, headSize);
        }

        Tensor[] parameters = source.getParameters();
        int index = 0;
        for (int head = 0; head < numHeads; head++) {
            queryProjections[head] = createLinear(parameters[index++], parameters[index++]);
            keyProjections[head] = createLinear(parameters[index++], parameters[index++]);
            valueProjections[head] = createLinear(parameters[index++], parameters[index++]);
        }
        outputProjection = createLinear(parameters[index++], parameters[index++]);
    }

    public CudaMultiHeadAttention(MultiHeadAttention source) {
        if (source == null) {
            throw new IllegalArgumentException("MultiHeadAttention must not be null");
        }

        this.embeddingSize = source.getParameters()[0].shape(0);
        this.numHeads = (source.getParameters().length - 2) / 6;
        this.headSize = embeddingSize / numHeads;

        if (embeddingSize <= 0 || numHeads <= 0 || embeddingSize % numHeads != 0) {
            throw new IllegalArgumentException("Invalid MultiHeadAttention configuration");
        }

        queryProjections = new CudaLinear[numHeads];
        keyProjections = new CudaLinear[numHeads];
        valueProjections = new CudaLinear[numHeads];

        Tensor[] parameters = source.getParameters();
        int index = 0;

        for (int head = 0; head < numHeads; head++) {
            queryProjections[head] = createLinear(parameters[index++], parameters[index++]);
            keyProjections[head] = createLinear(parameters[index++], parameters[index++]);
            valueProjections[head] = createLinear(parameters[index++], parameters[index++]);
        }

        outputProjection = createLinear(parameters[index++], parameters[index++]);
    }

    public CudaTensor forward(CudaTensor input) {
        ensureOpen();
        validateInput(input);

        int sequenceLength = input.shape(0);
        CudaTensor mask = causalMask(sequenceLength);
        try (CudaTensor concatenated = CudaTensor.allocate(sequenceLength, embeddingSize)) {

            for (int head = 0; head < numHeads; head++) {
                try (CudaTensor queries = queryProjections[head].forward(input);
                     CudaTensor keys = keyProjections[head].forward(input);
                     CudaTensor values = valueProjections[head].forward(input);
                     CudaTensor keysTranspose = keys.transpose();
                     CudaTensor scores = queries.matmul(keysTranspose);
                     CudaTensor scaled = scores.multiply(1.0f / (float) Math.sqrt(headSize));
                     CudaTensor masked = scaled.add(mask);
                     CudaTensor attentionWeights = masked.softmax();
                     CudaTensor headOutput = attentionWeights.matmul(values)) {

                    CudaKernels.copyHead(
                            headOutput.rawDevicePointer(),
                            concatenated.rawDevicePointer(),
                            sequenceLength,
                            headSize,
                            embeddingSize,
                            head * headSize
                    );
                }
            }

            return outputProjection.forward(concatenated);
        }
    }

    public void startGenerationCache(int maxSequenceLength) {
        ensureOpen();
        if (maxSequenceLength <= 0) {
            throw new IllegalArgumentException("Maximum sequence length must be greater than zero");
        }
        closeGenerationCache();
        cachedKeys = new CudaTensor[numHeads];
        cachedValues = new CudaTensor[numHeads];
        cachedQueries = new CudaTensor[numHeads];
        cachedProjectedKeys = new CudaTensor[numHeads];
        cachedProjectedValues = new CudaTensor[numHeads];
        cachedHeadOutputs = new CudaTensor[numHeads];
        cachedConcatenated = CudaTensor.allocate(1, embeddingSize);
        cachedScores = CudaTensor.allocate(1, maxSequenceLength);
        for (int head = 0; head < numHeads; head++) {
            cachedKeys[head] = CudaTensor.allocate(maxSequenceLength, headSize);
            cachedValues[head] = CudaTensor.allocate(maxSequenceLength, headSize);
            cachedQueries[head] = CudaTensor.allocate(1, headSize);
            cachedProjectedKeys[head] = CudaTensor.allocate(1, headSize);
            cachedProjectedValues[head] = CudaTensor.allocate(1, headSize);
            cachedHeadOutputs[head] = CudaTensor.allocate(1, headSize);
            CudaKernels.zero(cachedKeys[head].rawDevicePointer(), cachedKeys[head].size());
            CudaKernels.zero(cachedValues[head].rawDevicePointer(), cachedValues[head].size());
        }
        cacheMaxSequenceLength = maxSequenceLength;
        cacheActive = true;
    }

    public CudaTensor forwardWithCache(CudaTensor input, int position) {
        ensureOpen();
        validateCachedInput(input, position);
        CudaTensor output = CudaTensor.allocate(1, embeddingSize);
        try {
            forwardWithCacheInto(input, position, output);
            return output;
        } catch (RuntimeException | Error e) {
            output.close();
            throw e;
        }
    }

    void forwardWithCacheInto(CudaTensor input, int position, CudaTensor output) {
        ensureOpen();
        validateCachedInput(input, position);
        if (output == null || output.rank() != 2 || output.shape(0) != 1 || output.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output has incorrect shape");
        }

        CudaKernels.zero(cachedConcatenated.rawDevicePointer(), cachedConcatenated.size());
        for (int head = 0; head < numHeads; head++) {
            queryProjections[head].forwardInto(input, cachedQueries[head]);
            keyProjections[head].forwardInto(input, cachedProjectedKeys[head]);
            valueProjections[head].forwardInto(input, cachedProjectedValues[head]);

            CudaKernels.copyRow(
                    cachedProjectedKeys[head].rawDevicePointer(),
                    cachedKeys[head].rawDevicePointer(),
                    headSize, 0, position
            );
            CudaKernels.copyRow(
                    cachedProjectedValues[head].rawDevicePointer(),
                    cachedValues[head].rawDevicePointer(),
                    headSize, 0, position
            );

            int cacheLength = position + 1;
            CudaBlas.matmulRightPrefixInto(
                    cachedQueries[head], cachedKeys[head], cacheLength, cachedScores
            );
            cachedScores.scaleInPlace(1.0f / (float) Math.sqrt(headSize));
            CudaKernels.softmaxInPlace(cachedScores.rawDevicePointer(), 1, cacheLength);
            CudaBlas.matmulLeftPrefixInto(
                    cachedScores, cacheLength, cachedValues[head], cacheLength, cachedHeadOutputs[head]
            );
            CudaKernels.copyHead(
                    cachedHeadOutputs[head].rawDevicePointer(),
                    cachedConcatenated.rawDevicePointer(),
                    1, headSize, embeddingSize, head * headSize
            );
        }

        outputProjection.forwardInto(cachedConcatenated, output);
    }

    private void validateCachedInput(CudaTensor input, int position) {
        validateInput(input);
        if (!cacheActive) {
            throw new IllegalStateException("Generation cache has not been initialized");
        }
        if (input.shape(0) != 1) {
            throw new IllegalArgumentException("Cached attention requires exactly one input row");
        }
        if (position < 0 || position >= cacheMaxSequenceLength) {
            throw new IllegalArgumentException("Generation position is outside the cache");
        }
        if (cachedConcatenated == null || cachedHeadOutputs == null
                || cachedScores == null || cachedQueries == null
                || cachedProjectedKeys == null || cachedProjectedValues == null) {
            throw new IllegalStateException("Generation cache workspaces are not initialized");
        }
    }

    public void clearGenerationCache() {
        ensureOpen();
        closeGenerationCache();
    }

    private void closeGenerationCache() {
        if (cachedKeys != null) {
            for (CudaTensor tensor : cachedKeys) if (tensor != null) tensor.close();
        }
        if (cachedValues != null) {
            for (CudaTensor tensor : cachedValues) if (tensor != null) tensor.close();
        }
        if (cachedQueries != null) {
            for (CudaTensor tensor : cachedQueries) if (tensor != null) tensor.close();
        }
        if (cachedProjectedKeys != null) {
            for (CudaTensor tensor : cachedProjectedKeys) if (tensor != null) tensor.close();
        }
        if (cachedProjectedValues != null) {
            for (CudaTensor tensor : cachedProjectedValues) if (tensor != null) tensor.close();
        }
        if (cachedHeadOutputs != null) {
            for (CudaTensor tensor : cachedHeadOutputs) if (tensor != null) tensor.close();
        }
        if (cachedConcatenated != null) {
            cachedConcatenated.close();
        }
        if (cachedScores != null) {
            cachedScores.close();
        }
        cachedKeys = null;
        cachedValues = null;
        cachedQueries = null;
        cachedProjectedKeys = null;
        cachedProjectedValues = null;
        cachedHeadOutputs = null;
        cachedConcatenated = null;
        cachedScores = null;
        cacheMaxSequenceLength = 0;
        cacheActive = false;
    }

    public CudaTensor backward(CudaTensor input, CudaTensor outputGradient) {
        ensureOpen();
        validateInput(input);
        if (outputGradient == null || outputGradient.rank() != 2
                || outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        int sequenceLength = input.shape(0);
        CudaTensor mask = causalMask(sequenceLength);
        try (CudaTensor concatenated = CudaTensor.allocate(sequenceLength, embeddingSize)) {

            for (int head = 0; head < numHeads; head++) {
                try (CudaTensor queries = queryProjections[head].forward(input);
                     CudaTensor keys = keyProjections[head].forward(input);
                     CudaTensor values = valueProjections[head].forward(input);
                     CudaTensor keysTranspose = keys.transpose();
                     CudaTensor scores = queries.matmul(keysTranspose);
                     CudaTensor scaled = scores.multiply(1.0f / (float) Math.sqrt(headSize));
                     CudaTensor masked = scaled.add(mask);
                     CudaTensor weights = masked.softmax();
                     CudaTensor headOutput = weights.matmul(values)) {
                    CudaKernels.copyHead(headOutput.rawDevicePointer(), concatenated.rawDevicePointer(),
                            sequenceLength, headSize, embeddingSize, head * headSize);
                }
            }

            try (CudaTensor concatenatedGradient = outputProjection.backward(concatenated, outputGradient);
                 CudaTensor inputGradient = CudaTensor.allocate(sequenceLength, embeddingSize)) {

                CudaKernels.zero(inputGradient.rawDevicePointer(), inputGradient.size());

                for (int head = 0; head < numHeads; head++) {
                    try (CudaTensor queries = queryProjections[head].forward(input);
                         CudaTensor keys = keyProjections[head].forward(input);
                         CudaTensor values = valueProjections[head].forward(input);
                         CudaTensor keysTranspose = keys.transpose();
                         CudaTensor scores = queries.matmul(keysTranspose);
                         CudaTensor scaled = scores.multiply(1.0f / (float) Math.sqrt(headSize));
                         CudaTensor masked = scaled.add(mask);
                         CudaTensor weights = masked.softmax();
                         CudaTensor headOutputGradient = CudaTensor.allocate(sequenceLength, headSize)) {

                        CudaKernels.extractHead(concatenatedGradient.rawDevicePointer(),
                                headOutputGradient.rawDevicePointer(), sequenceLength, headSize,
                                embeddingSize, head * headSize);

                        try (CudaTensor weightsTranspose = weights.transpose();
                             CudaTensor valuesTranspose = values.transpose();
                             CudaTensor valueGradient = weightsTranspose.matmul(headOutputGradient);
                             CudaTensor attentionWeightGradient = headOutputGradient.matmul(valuesTranspose);
                             CudaTensor scoreGradient = CudaTensor.allocate(sequenceLength, sequenceLength)) {

                            CudaKernels.softmaxBackward(weights.rawDevicePointer(),
                                    attentionWeightGradient.rawDevicePointer(),
                                    scoreGradient.rawDevicePointer(),
                                    sequenceLength, sequenceLength);
                            scoreGradient.scaleInPlace(1.0f / (float) Math.sqrt(headSize));

                            try (CudaTensor scoreGradientTranspose = scoreGradient.transpose();
                                 CudaTensor queryGradient = scoreGradient.matmul(keys);
                                 CudaTensor keyGradient = scoreGradientTranspose.matmul(queries);
                                 CudaTensor headInputGradient = queryProjections[head].backward(input, queryGradient);
                                 CudaTensor keyInputGradient = keyProjections[head].backward(input, keyGradient);
                                 CudaTensor valueInputGradient = valueProjections[head].backward(input, valueGradient)) {
                                inputGradient.addInPlace(headInputGradient);
                                inputGradient.addInPlace(keyInputGradient);
                                inputGradient.addInPlace(valueInputGradient);
                            }
                        }
                    }
                }

                return inputGradient.copy();
            }
        }
    }

    public static CudaTensor createCausalMask(int sequenceLength) {
        if (sequenceLength <= 0) {
            throw new IllegalArgumentException("Sequence length must be greater than zero");
        }
        return new CudaTensor(MultiHeadAttention.createCausalMask(sequenceLength));
    }

    public CudaTensor[] getParameters() {
        ensureOpen();
        CudaTensor[] parameters = new CudaTensor[numHeads * 6 + 2];
        int index = 0;
        for (int head = 0; head < numHeads; head++) {
            parameters[index++] = queryProjections[head].getWeights();
            parameters[index++] = queryProjections[head].getBias();
            parameters[index++] = keyProjections[head].getWeights();
            parameters[index++] = keyProjections[head].getBias();
            parameters[index++] = valueProjections[head].getWeights();
            parameters[index++] = valueProjections[head].getBias();
        }
        parameters[index++] = outputProjection.getWeights();
        parameters[index] = outputProjection.getBias();
        return parameters;
    }

    public CudaTensor[] getParameterGradients() {
        ensureOpen();
        CudaTensor[] gradients = new CudaTensor[numHeads * 6 + 2];
        int index = 0;
        for (int head = 0; head < numHeads; head++) {
            for (CudaTensor gradient : queryProjections[head].getParameterGradients()) gradients[index++] = gradient;
            for (CudaTensor gradient : keyProjections[head].getParameterGradients()) gradients[index++] = gradient;
            for (CudaTensor gradient : valueProjections[head].getParameterGradients()) gradients[index++] = gradient;
        }
        for (CudaTensor gradient : outputProjection.getParameterGradients()) gradients[index++] = gradient;
        return gradients;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        for (int head = 0; head < numHeads; head++) {
            queryProjections[head].close();
            keyProjections[head].close();
            valueProjections[head].close();
        }
        outputProjection.close();
        closeGenerationCache();
        if (cachedCausalMask != null) {
            cachedCausalMask.close();
            cachedCausalMask = null;
            cachedCausalMaskLength = 0;
        }
    }

    private CudaTensor causalMask(int sequenceLength) {
        if (cachedCausalMask == null || cachedCausalMaskLength != sequenceLength) {
            if (cachedCausalMask != null) cachedCausalMask.close();
            cachedCausalMask = createCausalMask(sequenceLength);
            cachedCausalMaskLength = sequenceLength;
        }
        return cachedCausalMask;
    }

    private static CudaLinear createLinear(Tensor weights, Tensor bias) {
        CudaLinear linear = new CudaLinear(weights.shape(0), weights.shape(1));
        try (CudaTensor cudaWeights = new CudaTensor(weights);
             CudaTensor cudaBias = new CudaTensor(bias)) {
            linear.setWeights(cudaWeights);
            linear.setBias(cudaBias);
        }
        return linear;
    }

    private void validateInput(CudaTensor input) {
        if (input == null) throw new IllegalArgumentException("Input must not be null");
        if (input.rank() != 2) throw new IllegalArgumentException("MultiHeadAttention input must be 2D");
        if (input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Input size does not match embedding size");
        }
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("CudaMultiHeadAttention is already closed");
    }
}

package de.lundlucenany9.llm;

public final class CudaMultiHeadAttention implements AutoCloseable {
    private final int embeddingSize;
    private final int numHeads;
    private final int headSize;
    private final CudaLinear qkvProjection;
    private final CudaLinear outputProjection;

    private CudaTensor cachedCausalMask;
    private int cachedCausalMaskLength;
    private CudaTensor cachedKeys;
    private CudaTensor cachedValues;
    private CudaTensor cachedQkv;
    private CudaTensor cachedConcatenated;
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

        Tensor[] parameters = source.getParameters();
        qkvProjection = createQkvLinear(parameters, embeddingSize, numHeads);
        outputProjection = createLinear(parameters[parameters.length - 2], parameters[parameters.length - 1]);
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

        Tensor[] parameters = source.getParameters();
        qkvProjection = createQkvLinear(parameters, embeddingSize, numHeads);
        outputProjection = createLinear(parameters[parameters.length - 2], parameters[parameters.length - 1]);
    }

    public CudaTensor forward(CudaTensor input) {
        ensureOpen();
        validateInput(input);

        int sequenceLength = input.shape(0);
        CudaTensor mask = causalMask(sequenceLength);
        try (CudaTensor qkv = qkvProjection.forward(input);
             CudaTensor concatenated = CudaTensor.allocate(sequenceLength, embeddingSize)) {

            for (int head = 0; head < numHeads; head++) {
                try (CudaTensor queries = CudaTensor.allocate(sequenceLength, headSize);
                     CudaTensor keys = CudaTensor.allocate(sequenceLength, headSize);
                     CudaTensor values = CudaTensor.allocate(sequenceLength, headSize)) {
                    copyQkvHead(qkv, queries, head, 0, sequenceLength);
                    copyQkvHead(qkv, keys, head, embeddingSize, sequenceLength);
                    copyQkvHead(qkv, values, head, 2 * embeddingSize, sequenceLength);

                    try (CudaTensor keysTranspose = keys.transpose();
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
        cachedKeys = CudaTensor.allocate(numHeads * maxSequenceLength, headSize);
        cachedValues = CudaTensor.allocate(numHeads * maxSequenceLength, headSize);
        cachedQkv = CudaTensor.allocate(1, 3 * embeddingSize);
        cachedConcatenated = CudaTensor.allocate(1, embeddingSize);
        CudaKernels.zero(cachedKeys.rawDevicePointer(), cachedKeys.size());
        CudaKernels.zero(cachedValues.rawDevicePointer(), cachedValues.size());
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

    void forwardWithCacheFusedNorm(CudaTensor input, CudaLayerNorm norm, int position, CudaTensor output) {
        ensureOpen();
        validateCachedInput(input, position);
        if (norm == null) throw new IllegalArgumentException("LayerNorm must not be null");
        norm.forwardLinearInto(input, qkvProjection, cachedQkv);
        CudaKernels.fusedQkvCachedMultiHeadAttention(
                cachedQkv.rawDevicePointer(), cachedKeys.rawDevicePointer(), cachedValues.rawDevicePointer(),
                cachedConcatenated.rawDevicePointer(), numHeads, position + 1, headSize, embeddingSize,
                1.0f / (float) Math.sqrt(headSize)
        );
        outputProjection.forwardInto(cachedConcatenated, output);
    }

    void forwardWithCacheInto(CudaTensor input, int position, CudaTensor output) {
        ensureOpen();
        validateCachedInput(input, position);
        if (output == null || output.rank() != 2 || output.shape(0) != 1 || output.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output has incorrect shape");
        }

        qkvProjection.forwardInto(input, cachedQkv);

        CudaKernels.fusedQkvCachedMultiHeadAttention(
                cachedQkv.rawDevicePointer(),
                cachedKeys.rawDevicePointer(),
                cachedValues.rawDevicePointer(),
                cachedConcatenated.rawDevicePointer(),
                numHeads,
                position + 1,
                headSize,
                embeddingSize,
                1.0f / (float) Math.sqrt(headSize)
        );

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
        if (cachedQkv == null || cachedConcatenated == null) {
            throw new IllegalStateException("Generation cache workspaces are not initialized");
        }
    }

    public void clearGenerationCache() {
        ensureOpen();
        closeGenerationCache();
    }

    private void closeGenerationCache() {
        if (cachedKeys != null) {
            cachedKeys.close();
        }
        if (cachedValues != null) {
            cachedValues.close();
        }
        if (cachedQkv != null) {
            cachedQkv.close();
        }
        if (cachedConcatenated != null) {
            cachedConcatenated.close();
        }
        cachedKeys = null;
        cachedValues = null;
        cachedQkv = null;
        cachedConcatenated = null;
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
        try (CudaTensor qkv = qkvProjection.forward(input);
             CudaTensor concatenated = CudaTensor.allocate(sequenceLength, embeddingSize)) {

            for (int head = 0; head < numHeads; head++) {
                try (CudaTensor queries = CudaTensor.allocate(sequenceLength, headSize);
                     CudaTensor keys = CudaTensor.allocate(sequenceLength, headSize);
                     CudaTensor values = CudaTensor.allocate(sequenceLength, headSize)) {
                    copyQkvHead(qkv, queries, head, 0, sequenceLength);
                    copyQkvHead(qkv, keys, head, embeddingSize, sequenceLength);
                    copyQkvHead(qkv, values, head, 2 * embeddingSize, sequenceLength);

                    try (CudaTensor keysTranspose = keys.transpose();
                         CudaTensor scores = queries.matmul(keysTranspose);
                         CudaTensor scaled = scores.multiply(1.0f / (float) Math.sqrt(headSize));
                         CudaTensor masked = scaled.add(mask);
                         CudaTensor weights = masked.softmax();
                         CudaTensor headOutput = weights.matmul(values)) {
                        CudaKernels.copyHead(headOutput.rawDevicePointer(), concatenated.rawDevicePointer(),
                                sequenceLength, headSize, embeddingSize, head * headSize);
                    }
                }
            }

            try (CudaTensor concatenatedGradient = outputProjection.backward(concatenated, outputGradient);
                 CudaTensor inputGradient = CudaTensor.allocate(sequenceLength, embeddingSize)) {

                CudaKernels.zero(inputGradient.rawDevicePointer(), inputGradient.size());

                try (CudaTensor qkvGradient = CudaTensor.allocate(sequenceLength, 3 * embeddingSize)) {
                    CudaKernels.zero(qkvGradient.rawDevicePointer(), qkvGradient.size());

                    for (int head = 0; head < numHeads; head++) {
                        try (CudaTensor queries = CudaTensor.allocate(sequenceLength, headSize);
                             CudaTensor keys = CudaTensor.allocate(sequenceLength, headSize);
                             CudaTensor values = CudaTensor.allocate(sequenceLength, headSize);
                             CudaTensor headOutputGradient = CudaTensor.allocate(sequenceLength, headSize)) {

                            copyQkvHead(qkv, queries, head, 0, sequenceLength);
                            copyQkvHead(qkv, keys, head, embeddingSize, sequenceLength);
                            copyQkvHead(qkv, values, head, 2 * embeddingSize, sequenceLength);

                            CudaKernels.extractHead(concatenatedGradient.rawDevicePointer(),
                                    headOutputGradient.rawDevicePointer(), sequenceLength, headSize,
                                    embeddingSize, head * headSize);

                            try (CudaTensor keysTranspose = keys.transpose();
                                 CudaTensor valuesTranspose = values.transpose();
                                 CudaTensor scores = queries.matmul(keysTranspose);
                                 CudaTensor scaled = scores.multiply(1.0f / (float) Math.sqrt(headSize));
                                 CudaTensor masked = scaled.add(mask);
                                 CudaTensor weights = masked.softmax();
                                 CudaTensor weightsTranspose = weights.transpose();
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
                                     CudaTensor keyGradient = scoreGradientTranspose.matmul(queries)) {
                                    insertQkvGradient(queryGradient, qkvGradient, head, 0, sequenceLength);
                                    insertQkvGradient(keyGradient, qkvGradient, head, embeddingSize, sequenceLength);
                                    insertQkvGradient(valueGradient, qkvGradient, head, 2 * embeddingSize, sequenceLength);
                                }
                            }
                        }
                    }

                    try (CudaTensor qkvInputGradient = qkvProjection.backward(input, qkvGradient)) {
                        inputGradient.addInPlace(qkvInputGradient);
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
        return new CudaTensor[]{
                qkvProjection.getWeights(),
                qkvProjection.getBias(),
                outputProjection.getWeights(),
                outputProjection.getBias()
        };
    }

    public CudaTensor[] getParameterGradients() {
        ensureOpen();
        CudaTensor[] qkvGradients = qkvProjection.getParameterGradients();
        CudaTensor[] outputGradients = outputProjection.getParameterGradients();
        return new CudaTensor[]{
                qkvGradients[0], qkvGradients[1],
                outputGradients[0], outputGradients[1]
        };
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        qkvProjection.close();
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

    private static CudaLinear createQkvLinear(Tensor[] parameters, int embeddingSize, int numHeads) {
        int headSize = embeddingSize / numHeads;
        Tensor qkvWeights = new Tensor(embeddingSize, 3 * embeddingSize);
        Tensor qkvBias = new Tensor(3 * embeddingSize);

        int index = 0;
        for (int head = 0; head < numHeads; head++) {
            Tensor queryWeights = parameters[index++];
            Tensor queryBias = parameters[index++];
            Tensor keyWeights = parameters[index++];
            Tensor keyBias = parameters[index++];
            Tensor valueWeights = parameters[index++];
            Tensor valueBias = parameters[index++];

            int queryOffset = head * headSize;
            int keyOffset = embeddingSize + queryOffset;
            int valueOffset = 2 * embeddingSize + queryOffset;

            for (int row = 0; row < embeddingSize; row++) {
                for (int column = 0; column < headSize; column++) {
                    qkvWeights.set(queryWeights.get(row, column), row, queryOffset + column);
                    qkvWeights.set(keyWeights.get(row, column), row, keyOffset + column);
                    qkvWeights.set(valueWeights.get(row, column), row, valueOffset + column);
                }
            }

            for (int column = 0; column < headSize; column++) {
                qkvBias.set(queryBias.get(column), queryOffset + column);
                qkvBias.set(keyBias.get(column), keyOffset + column);
                qkvBias.set(valueBias.get(column), valueOffset + column);
            }
        }

        return createLinear(qkvWeights, qkvBias);
    }

    private void copyQkvHead(CudaTensor qkv, CudaTensor destination, int head, int sectionOffset, int rows) {
        CudaKernels.extractColumns(
                qkv.rawDevicePointer(),
                destination.rawDevicePointer(),
                rows,
                3 * embeddingSize,
                headSize,
                sectionOffset + head * headSize
        );
    }

    private void insertQkvGradient(CudaTensor source, CudaTensor qkvGradient, int head, int sectionOffset, int rows) {
        CudaKernels.insertColumns(
                source.rawDevicePointer(),
                qkvGradient.rawDevicePointer(),
                rows,
                3 * embeddingSize,
                headSize,
                sectionOffset + head * headSize
        );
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
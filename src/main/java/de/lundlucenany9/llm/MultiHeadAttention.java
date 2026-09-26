package de.lundlucenany9.llm;

public class MultiHeadAttention implements Attention {

    private final int embeddingSize;
    private final int numHeads;
    private final int headSize;

    private final Linear[] queryProjections;
    private final Linear[] keyProjections;
    private final Linear[] valueProjections;
    private final Linear outputProjection;

    public MultiHeadAttention(int embeddingSize, int numHeads) {
        if (embeddingSize <= 0) {
            throw new IllegalArgumentException(
                    "Embedding size must be greater than zero"
            );
        }

        if (numHeads <= 0) {
            throw new IllegalArgumentException(
                    "Number of heads must be greater than zero"
            );
        }

        if (embeddingSize % numHeads != 0) {
            throw new IllegalArgumentException(
                    "Embedding size must be divisible by number of heads"
            );
        }

        this.embeddingSize = embeddingSize;
        this.numHeads = numHeads;
        this.headSize = embeddingSize / numHeads;

        queryProjections = new Linear[numHeads];
        keyProjections = new Linear[numHeads];
        valueProjections = new Linear[numHeads];

        for (int head = 0; head < numHeads; head++) {
            queryProjections[head] = new Linear(embeddingSize, headSize);
            keyProjections[head] = new Linear(embeddingSize, headSize);
            valueProjections[head] = new Linear(embeddingSize, headSize);
        }

        outputProjection = new Linear(embeddingSize, embeddingSize);
    }

    public static Tensor createCausalMask(int sequenceLength) {
        if (sequenceLength <= 0) {
            throw new IllegalArgumentException("Sequence length must be greater than zero");
        }

        Tensor mask = new Tensor(sequenceLength, sequenceLength);

        for (int row = 0; row < sequenceLength; row++) {
            for (int column = 0; column < sequenceLength; column++) {
                if (column > row) {
                    mask.set(Float.NEGATIVE_INFINITY, row, column);
                }
            }
        }

        return mask;
    }

    @Override
    public Tensor forward(Tensor input) {
        validateInput(input);

        int sequenceLength = input.shape(0);

        Tensor concatenated = new Tensor(sequenceLength, embeddingSize);        Tensor causalMask = createCausalMask(sequenceLength);

        for (int head = 0; head < numHeads; head++) {
            Tensor queries = queryProjections[head].forward(input);
            Tensor keys = keyProjections[head].forward(input);
            Tensor values = valueProjections[head].forward(input);

            Tensor scores = queries.matmul(keys.transpose());
            scores = scores.multiply(
                    1.0f / (float) Math.sqrt(headSize)
            );            scores = scores.add(causalMask);

            Tensor attentionWeights = softmaxRows(scores);
            Tensor headOutput = attentionWeights.matmul(values);

            for (int row = 0; row < sequenceLength; row++) {
                for (int dimension = 0; dimension < headSize; dimension++) {
                    int outputDimension = head * headSize + dimension;

                    concatenated.set(
                            headOutput.get(row, dimension),
                            row,
                            outputDimension
                    );
                }
            }
        }

        return outputProjection.forward(concatenated);
    }

    public Tensor backward(Tensor input, Tensor outputGradient) {
        validateInput(input);

        if (outputGradient.rank() != 2
                || outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        int sequenceLength = input.shape(0);
        Tensor concatenated = new Tensor(sequenceLength, embeddingSize);
        Tensor[] attentionWeights = new Tensor[numHeads];
        Tensor[] queries = new Tensor[numHeads];
        Tensor[] keys = new Tensor[numHeads];
        Tensor[] values = new Tensor[numHeads];

        for (int head = 0; head < numHeads; head++) {
            queries[head] = queryProjections[head].forward(input);
            keys[head] = keyProjections[head].forward(input);
            values[head] = valueProjections[head].forward(input);

            Tensor scores = queries[head].matmul(keys[head].transpose());
            scores = scores.multiply(1.0f / (float) Math.sqrt(headSize));
            scores = scores.add(createCausalMask(sequenceLength));

            attentionWeights[head] = softmaxRows(scores);

            Tensor headOutput = attentionWeights[head].matmul(values[head]);
            for (int row = 0; row < sequenceLength; row++) {
                for (int dimension = 0; dimension < headSize; dimension++) {
                    concatenated.set(
                            headOutput.get(row, dimension),
                            row,
                            head * headSize + dimension
                    );
                }
            }
        }

        Tensor concatenatedGradient = outputProjection.backward(concatenated, outputGradient);
        Tensor inputGradient = new Tensor(input.shape());
        float scale = 1.0f / (float) Math.sqrt(headSize);

        for (int head = 0; head < numHeads; head++) {
            Tensor headOutputGradient = new Tensor(sequenceLength, headSize);

            for (int row = 0; row < sequenceLength; row++) {
                for (int dimension = 0; dimension < headSize; dimension++) {
                    headOutputGradient.set(
                            concatenatedGradient.get(row, head * headSize + dimension),
                            row,
                            dimension
                    );
                }
            }

            Tensor valueGradient = attentionWeights[head].transpose().matmul(headOutputGradient);
            Tensor attentionWeightGradient = headOutputGradient.matmul(values[head].transpose());
            Tensor scoreGradient = new Tensor(sequenceLength, sequenceLength);

            for (int row = 0; row < sequenceLength; row++) {
                float weightedGradientSum = 0.0f;

                for (int column = 0; column < sequenceLength; column++) {
                    weightedGradientSum +=
                            attentionWeightGradient.get(row, column)
                                    * attentionWeights[head].get(row, column);
                }

                for (int column = 0; column < sequenceLength; column++) {
                    float weight = attentionWeights[head].get(row, column);
                    float gradient = weight * (
                            attentionWeightGradient.get(row, column)
                                    - weightedGradientSum
                    );
                    scoreGradient.set(gradient * scale, row, column);
                }
            }

            Tensor queryGradient = scoreGradient.matmul(keys[head]);
            Tensor keyGradient = scoreGradient.transpose().matmul(queries[head]);

            Tensor headInputGradient = queryProjections[head].backward(input, queryGradient);
            headInputGradient = headInputGradient.add(
                    keyProjections[head].backward(input, keyGradient)
            );
            headInputGradient = headInputGradient.add(
                    valueProjections[head].backward(input, valueGradient)
            );

            inputGradient = inputGradient.add(headInputGradient);
        }

        return inputGradient;
    }

    private Tensor softmaxRows(Tensor scores) {
        Tensor result = new Tensor(scores.shape());

        for (int row = 0; row < scores.shape(0); row++) {
            Tensor rowScores = new Tensor(scores.shape(1));

            for (int column = 0; column < scores.shape(1); column++) {
                rowScores.set(
                        scores.get(row, column),
                        column
                );
            }

            Tensor rowSoftmax = rowScores.softmax();

            for (int column = 0; column < scores.shape(1); column++) {
                result.set(
                        rowSoftmax.get(column),
                        row,
                        column
                );
            }
        }

        return result;
    }

    public Tensor[] getParameters() {
        Tensor[] parameters = new Tensor[numHeads * 6 + 2];
        int index = 0;

        for (int head = 0; head < numHeads; head++) {
            for (Tensor parameter : queryProjections[head].getParameters()) {
                parameters[index++] = parameter;
            }
            for (Tensor parameter : keyProjections[head].getParameters()) {
                parameters[index++] = parameter;
            }
            for (Tensor parameter : valueProjections[head].getParameters()) {
                parameters[index++] = parameter;
            }
        }

        for (Tensor parameter : outputProjection.getParameters()) {
            parameters[index++] = parameter;
        }

        return parameters;
    }

    public Tensor[] getParameterGradients() {
        Tensor[] gradients = new Tensor[numHeads * 6 + 2];
        int index = 0;

        for (int head = 0; head < numHeads; head++) {
            for (Tensor gradient : queryProjections[head].getParameterGradients()) {
                gradients[index++] = gradient;
            }
            for (Tensor gradient : keyProjections[head].getParameterGradients()) {
                gradients[index++] = gradient;
            }
            for (Tensor gradient : valueProjections[head].getParameterGradients()) {
                gradients[index++] = gradient;
            }
        }

        for (Tensor gradient : outputProjection.getParameterGradients()) {
            gradients[index++] = gradient;
        }

        return gradients;
    }

    private void validateInput(Tensor input) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException(
                    "MultiHeadAttention input must be 2D"
            );
        }

        if (input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException(
                    "Input size does not match embedding size"
            );
        }
    }
}
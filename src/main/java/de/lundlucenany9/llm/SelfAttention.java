package de.lundlucenany9.llm;

public class SelfAttention implements Attention{

    private final int embeddingSize;
    private final Linear queryProjection;
    private final Linear keyProjection;
    private final Linear valueProjection;

    public SelfAttention(int embeddingSize) {
        if (embeddingSize <= 0) {
            throw new IllegalArgumentException("Embedding size must be greater than zero");
        }

        this.embeddingSize = embeddingSize;
        this.queryProjection = new Linear(embeddingSize, embeddingSize);
        this.keyProjection = new Linear(embeddingSize, embeddingSize);
        this.valueProjection = new Linear(embeddingSize, embeddingSize);
    }

    @Override
    public Tensor forward(Tensor input) {
        validateInput(input);

        Tensor queries = queryProjection.forward(input);
        Tensor keys = keyProjection.forward(input);
        Tensor values = valueProjection.forward(input);

        Tensor attentionWeights = computeAttentionWeights(queries, keys);

        return attentionWeights.matmul(values);
    }

    public Tensor computeAttentionWeights(Tensor input) {
        validateInput(input);

        Tensor queries = queryProjection.forward(input);
        Tensor keys = keyProjection.forward(input);

        return computeAttentionWeights(queries, keys);
    }

    private Tensor computeAttentionWeights(Tensor queries, Tensor keys) {
        Tensor scores = queries.matmul(keys.transpose());
        scores = scores.multiply(1.0f / (float) Math.sqrt(embeddingSize));

        Tensor attentionWeights = new Tensor(scores.shape());

        for (int row = 0; row < scores.shape(0); row++) {
            Tensor rowScores = new Tensor(scores.shape(1));

            for (int column = 0; column < scores.shape(1); column++) {
                rowScores.set(scores.get(row, column), column);
            }

            Tensor rowSoftmax = rowScores.softmax();

            for (int column = 0; column < scores.shape(1); column++) {
                attentionWeights.set(rowSoftmax.get(column), row, column);
            }
        }

        return attentionWeights;
    }

    @Override
    public Tensor backward(Tensor input, Tensor outputGradient) {
        validateInput(input);

        if (outputGradient.rank() != 2
                || outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        Tensor queries = queryProjection.forward(input);
        Tensor keys = keyProjection.forward(input);
        Tensor values = valueProjection.forward(input);
        Tensor attentionWeights = computeAttentionWeights(queries, keys);

        Tensor valueGradient = attentionWeights.transpose().matmul(outputGradient);
        Tensor attentionWeightGradient = outputGradient.matmul(values.transpose());
        Tensor scoreGradient = new Tensor(attentionWeights.shape());
        float scale = 1.0f / (float) Math.sqrt(embeddingSize);

        for (int row = 0; row < attentionWeights.shape(0); row++) {
            float weightedGradientSum = 0.0f;

            for (int column = 0; column < attentionWeights.shape(1); column++) {
                weightedGradientSum +=
                        attentionWeightGradient.get(row, column)
                                * attentionWeights.get(row, column);
            }

            for (int column = 0; column < attentionWeights.shape(1); column++) {
                float weight = attentionWeights.get(row, column);
                float gradient = weight * (
                        attentionWeightGradient.get(row, column)
                                - weightedGradientSum
                );
                scoreGradient.set(gradient * scale, row, column);
            }
        }

        Tensor queryGradient = scoreGradient.matmul(keys);
        Tensor keyGradient = scoreGradient.transpose().matmul(queries);

        Tensor inputGradient = queryProjection.backward(input, queryGradient);
        inputGradient = inputGradient.add(
                keyProjection.backward(input, keyGradient)
        );
        inputGradient = inputGradient.add(
                valueProjection.backward(input, valueGradient)
        );

        return inputGradient;
    }

    Linear getQueryProjection() { return queryProjection; }
    Linear getKeyProjection() { return keyProjection; }
    Linear getValueProjection() { return valueProjection; }

    private void validateInput(Tensor input) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException("SelfAttention input must be 2D");
        }

        if (input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Input size does not match embedding size");
        }
    }
}

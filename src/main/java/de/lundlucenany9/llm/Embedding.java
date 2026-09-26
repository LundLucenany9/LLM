package de.lundlucenany9.llm;

import java.util.Random;

public class Embedding {

    private final int vocabularySize;
    private final int embeddingSize;
    private final Tensor weights;    private Tensor weightGradient;

    public Embedding(int vocabularySize, int embeddingSize) {
        if (vocabularySize <= 0 || embeddingSize <= 0) {
            throw new IllegalArgumentException("Embedding sizes must be greater than zero");
        }

        this.vocabularySize = vocabularySize;
        this.embeddingSize = embeddingSize;
        this.weights = new Tensor(vocabularySize, embeddingSize);

        initializeWeights();
    }

    private void initializeWeights() {
        Random random = new Random();
        float limit = (float) (1.0 / Math.sqrt(embeddingSize));

        for (int token = 0; token < vocabularySize; token++) {
            for (int dimension = 0; dimension < embeddingSize; dimension++) {
                float value = -limit + random.nextFloat() * (2.0f * limit);
                weights.set(value, token, dimension);
            }
        }
    }

    public Tensor forward(int[] tokenIds) {
        if (tokenIds.length == 0) {
            throw new IllegalArgumentException("Token IDs must not be empty");
        }

        Tensor output = new Tensor(tokenIds.length, embeddingSize);

        for (int i = 0; i < tokenIds.length; i++) {
            int tokenId = tokenIds[i];

            if (tokenId < 0 || tokenId >= vocabularySize) {
                throw new IllegalArgumentException("Token ID is outside the vocabulary");
            }

            for (int dimension = 0; dimension < embeddingSize; dimension++) {
                output.set(weights.get(tokenId, dimension), i, dimension);
            }
        }

        return output;
    }

    public Tensor backward(int[] tokenIds, Tensor outputGradient) {
        if (tokenIds == null || tokenIds.length == 0) {
            throw new IllegalArgumentException("Token IDs must not be empty");
        }

        if (outputGradient.rank() != 2
                || outputGradient.shape(0) != tokenIds.length
                || outputGradient.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        weightGradient = new Tensor(vocabularySize, embeddingSize);

        for (int i = 0; i < tokenIds.length; i++) {
            int tokenId = tokenIds[i];

            if (tokenId < 0 || tokenId >= vocabularySize) {
                throw new IllegalArgumentException("Token ID is outside the vocabulary");
            }

            for (int dimension = 0; dimension < embeddingSize; dimension++) {
                weightGradient.set(
                        weightGradient.get(tokenId, dimension) + outputGradient.get(i, dimension),
                        tokenId,
                        dimension
                );
            }
        }

        return weightGradient;
    }

    public Tensor getWeights() {
        return weights;
    }

    public Tensor getWeightGradient() {
        if (weightGradient == null) {
            throw new IllegalStateException("No weight gradient has been calculated yet");
        }
        return weightGradient;
    }
}

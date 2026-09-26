package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class LanguageModelBackwardTest {

    @Test
    void backwardReturnsCorrectEmbeddingGradientShape() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 2, 16
        );

        int[] tokenIds = {1, 3, 5};

        Tensor outputGradient = new Tensor(3, 10);

        Tensor embeddingGradient = model.backward(
                tokenIds,
                outputGradient
        );

        assertEquals(2, embeddingGradient.rank());
        assertEquals(10, embeddingGradient.shape(0));
        assertEquals(4, embeddingGradient.shape(1));
    }

    @Test
    void backwardMatchesNumericalEmbeddingGradient() {
        LanguageModel model = new LanguageModel(
                5, 3, 1, 6, 1, 8
        );

        int[] tokenIds = {1, 2};

        Tensor outputGradient = new Tensor(2, 5);

        outputGradient.set(1.0f, 0, 0);
        outputGradient.set(-0.5f, 0, 1);
        outputGradient.set(0.3f, 0, 2);
        outputGradient.set(0.7f, 0, 3);
        outputGradient.set(-0.2f, 0, 4);

        outputGradient.set(-0.4f, 1, 0);
        outputGradient.set(0.6f, 1, 1);
        outputGradient.set(-0.8f, 1, 2);
        outputGradient.set(0.2f, 1, 3);
        outputGradient.set(0.5f, 1, 4);

        Tensor embeddingGradient = model.backward(
                tokenIds,
                outputGradient
        );

        Tensor embeddingWeights = model.getEmbedding().getWeights();

        int token = 1;
        int dimension = 0;

        float originalValue = embeddingWeights.get(token, dimension);
        float epsilon = 0.01f;

        embeddingWeights.set(
                originalValue + epsilon,
                token,
                dimension
        );

        float lossPlus = weightedOutputSum(
                model.forward(tokenIds),
                outputGradient
        );

        embeddingWeights.set(
                originalValue - epsilon,
                token,
                dimension
        );

        float lossMinus = weightedOutputSum(
                model.forward(tokenIds),
                outputGradient
        );

        embeddingWeights.set(
                originalValue,
                token,
                dimension
        );

        float numericalGradient =
                (lossPlus - lossMinus) / (2.0f * epsilon);

        assertEquals(
                numericalGradient,
                embeddingGradient.get(token, dimension),
                0.1f
        );
    }

    private static float weightedOutputSum(
            Tensor output,
            Tensor gradient
    ) {
        float sum = 0.0f;

        for (int row = 0; row < output.shape(0); row++) {
            for (int column = 0; column < output.shape(1); column++) {
                sum += output.get(row, column)
                        * gradient.get(row, column);
            }
        }

        return sum;
    }
}
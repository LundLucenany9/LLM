package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LanguageModelTest {

    @Test
    void outputHasCorrectShape() {
        LanguageModel model = new LanguageModel(
                100,
                8,
                2,
                16,
                2,
                32
        );

        int[] tokens = {1, 5, 10, 20};

        Tensor logits = model.forward(tokens);

        assertEquals(2, logits.rank());
        assertEquals(4, logits.shape(0));
        assertEquals(100, logits.shape(1));
    }

    @Test
    void modelCanProcessDifferentSequenceLengths() {
        LanguageModel model = new LanguageModel(
                100,
                8,
                2,
                16,
                2,
                32
        );

        Tensor logits = model.forward(new int[]{1, 2, 3});

        assertEquals(3, logits.shape(0));
        assertEquals(100, logits.shape(1));
    }

    @Test
    void rejectsEmptyInput() {
        LanguageModel model = new LanguageModel(
                100,
                8,
                2,
                16,
                2,
                32
        );

        assertThrows(
                IllegalArgumentException.class,
                () -> model.forward(new int[0])
        );
    }

    @Test
    void rejectsSequenceLongerThanMaximum() {
        LanguageModel model = new LanguageModel(
                100,
                8,
                2,
                16,
                2,
                3
        );

        assertThrows(
                IllegalArgumentException.class,
                () -> model.forward(new int[]{1, 2, 3, 4})
        );
    }

    @Test
    void rejectsTokenOutsideVocabulary() {
        LanguageModel model = new LanguageModel(
                100,
                8,
                2,
                16,
                2,
                32
        );

        assertThrows(
                IllegalArgumentException.class,
                () -> model.forward(new int[]{1, 100})
        );
    }

    @Test
    void rejectsInvalidNumberOfLayers() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new LanguageModel(100, 8, 2, 16, 0, 32)
        );
    }

    @Test
    void backwardAccumulatesParameterGradients() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 1, 16
        );

        int[] tokenIds = {1, 3, 5};
        Tensor outputGradient = new Tensor(3, 10);
        outputGradient.fill(1.0f);

        model.backward(tokenIds, outputGradient);

        Tensor[] firstGradients = model.getParameterGradients();
        float[] firstValues = new float[firstGradients.length];
        for (int i = 0; i < firstGradients.length; i++) {
            firstValues[i] = firstGradients[i].getFlat(0);
        }

        model.backward(tokenIds, outputGradient);

        Tensor[] accumulatedGradients = model.getParameterGradients();
        for (int i = 0; i < accumulatedGradients.length; i++) {
            assertEquals(
                    firstValues[i] * 2.0f,
                    accumulatedGradients[i].getFlat(0),
                    1e-5f
            );
        }

        model.zeroGradients();

        for (Tensor gradient : model.getParameterGradients()) {
            assertEquals(0.0f, gradient.getFlat(0));
        }
    }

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
}
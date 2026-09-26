package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CrossEntropyLossBackwardTest {

    @Test
    void backwardReturnsCorrectShape() {
        Tensor logits = new Tensor(2, 4);

        int[] targets = {1, 3};

        Tensor gradient = CrossEntropyLoss.backward(logits, targets);

        assertEquals(2, gradient.rank());
        assertEquals(2, gradient.shape(0));
        assertEquals(4, gradient.shape(1));
    }

    @Test
    void backwardMatchesNumericalGradient() {
        Tensor logits = new Tensor(2, 3);

        logits.set(1.2f, 0, 0);
        logits.set(-0.4f, 0, 1);
        logits.set(0.7f, 0, 2);

        logits.set(-0.3f, 1, 0);
        logits.set(0.8f, 1, 1);
        logits.set(1.1f, 1, 2);

        int[] targets = {2, 0};

        Tensor gradient = CrossEntropyLoss.backward(logits, targets);

        float epsilon = 0.01f;
        int row = 0;
        int column = 1;

        float originalValue = logits.get(row, column);

        logits.set(originalValue + epsilon, row, column);
        float lossPlus = CrossEntropyLoss.forward(logits, targets);

        logits.set(originalValue - epsilon, row, column);
        float lossMinus = CrossEntropyLoss.forward(logits, targets);

        logits.set(originalValue, row, column);

        float numericalGradient =
                (lossPlus - lossMinus) / (2.0f * epsilon);

        assertEquals(
                numericalGradient,
                gradient.get(row, column),
                0.02f
        );
    }

    @Test
    void gradientRowsSumToZero() {
        Tensor logits = new Tensor(2, 3);
        int[] targets = {0, 2};

        Tensor gradient = CrossEntropyLoss.backward(logits, targets);

        for (int row = 0; row < gradient.shape(0); row++) {
            float sum = 0.0f;

            for (int column = 0; column < gradient.shape(1); column++) {
                sum += gradient.get(row, column);
            }

            assertEquals(0.0f, sum, 0.0001f);
        }
    }
}
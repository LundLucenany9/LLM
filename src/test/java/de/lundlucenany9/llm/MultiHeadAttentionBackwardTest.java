package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class MultiHeadAttentionBackwardTest {

    @Test
    void backwardReturnsCorrectInputGradientShape() {
        MultiHeadAttention attention = new MultiHeadAttention(4, 2);
        Tensor input = new Tensor(3, 4);
        Tensor outputGradient = new Tensor(3, 4);

        Tensor inputGradient = attention.backward(input, outputGradient);

        assertEquals(2, inputGradient.rank());
        assertEquals(3, inputGradient.shape(0));
        assertEquals(4, inputGradient.shape(1));
    }

    @Test
    void backwardMatchesNumericalInputGradient() {
        MultiHeadAttention attention = new MultiHeadAttention(4, 2);

        Tensor input = new Tensor(3, 4);
        input.set(0.2f, 0, 0);
        input.set(-0.4f, 0, 1);
        input.set(0.7f, 0, 2);
        input.set(0.1f, 0, 3);
        input.set(-0.3f, 1, 0);
        input.set(0.8f, 1, 1);
        input.set(-0.2f, 1, 2);
        input.set(0.5f, 1, 3);
        input.set(0.6f, 2, 0);
        input.set(-0.1f, 2, 1);
        input.set(0.3f, 2, 2);
        input.set(-0.7f, 2, 3);

        Tensor outputGradient = new Tensor(3, 4);
        outputGradient.set(1.0f, 0, 0);
        outputGradient.set(-0.5f, 0, 1);
        outputGradient.set(0.8f, 0, 2);
        outputGradient.set(0.2f, 0, 3);
        outputGradient.set(-0.3f, 1, 0);
        outputGradient.set(0.6f, 1, 1);
        outputGradient.set(-0.7f, 1, 2);
        outputGradient.set(0.4f, 1, 3);
        outputGradient.set(0.5f, 2, 0);
        outputGradient.set(-0.2f, 2, 1);
        outputGradient.set(0.3f, 2, 2);
        outputGradient.set(-0.6f, 2, 3);

        Tensor inputGradient = attention.backward(input, outputGradient);

        float epsilon = 0.01f;
        int row = 1;
        int dimension = 2;
        float originalValue = input.get(row, dimension);

        input.set(originalValue + epsilon, row, dimension);
        float lossPlus = weightedOutputSum(attention.forward(input), outputGradient);

        input.set(originalValue - epsilon, row, dimension);
        float lossMinus = weightedOutputSum(attention.forward(input), outputGradient);

        input.set(originalValue, row, dimension);

        float numericalGradient = (lossPlus - lossMinus) / (2.0f * epsilon);

        assertEquals(numericalGradient, inputGradient.get(row, dimension), 0.03f);
    }

    private static float weightedOutputSum(Tensor output, Tensor gradient) {
        float sum = 0.0f;

        for (int row = 0; row < output.shape(0); row++) {
            for (int column = 0; column < output.shape(1); column++) {
                sum += output.get(row, column) * gradient.get(row, column);
            }
        }

        return sum;
    }
}

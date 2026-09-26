package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class TransformerBlockBackwardTest {

    @Test
    void backwardReturnsCorrectInputGradientShape() {
        TransformerBlock block = new TransformerBlock(4, 2, 8);
        Tensor input = new Tensor(2, 4);
        Tensor outputGradient = new Tensor(2, 4);

        Tensor inputGradient = block.backward(input, outputGradient);

        assertEquals(2, inputGradient.rank());
        assertEquals(2, inputGradient.shape(0));
        assertEquals(4, inputGradient.shape(1));
    }

    @Test
    void backwardMatchesNumericalGradient() {
        TransformerBlock block = new TransformerBlock(2, 1, 3);

        Tensor input = new Tensor(2, 2);
        input.set(0.5f, 0, 0);
        input.set(-0.7f, 0, 1);
        input.set(1.1f, 1, 0);
        input.set(0.3f, 1, 1);

        Tensor outputGradient = new Tensor(2, 2);
        outputGradient.set(1.2f, 0, 0);
        outputGradient.set(-0.8f, 0, 1);
        outputGradient.set(0.6f, 1, 0);
        outputGradient.set(-1.1f, 1, 1);

        Tensor inputGradient = block.backward(input, outputGradient);

        float epsilon = 0.01f;
        float originalValue = input.get(0, 0);

        input.set(originalValue + epsilon, 0, 0);
        float lossPlus = weightedOutputSum(block.forward(input), outputGradient);

        input.set(originalValue - epsilon, 0, 0);
        float lossMinus = weightedOutputSum(block.forward(input), outputGradient);

        float numericalGradient = (lossPlus - lossMinus) / (2.0f * epsilon);

        assertEquals(numericalGradient, inputGradient.get(0, 0), 0.05f);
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

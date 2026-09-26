package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class GeluBackwardTest {

    @Test
    void backwardMatchesNumericalGradient() {
        Tensor input = new Tensor(3);
        input.set(-1.0f, 0);
        input.set(0.5f, 1);
        input.set(2.0f, 2);

        Tensor outputGradient = new Tensor(3);
        outputGradient.set(1.0f, 0);
        outputGradient.set(-2.0f, 1);
        outputGradient.set(0.5f, 2);

        Tensor inputGradient = Gelu.backward(input, outputGradient);

        float epsilon = 0.01f;
        int index = 1;
        float originalValue = input.get(index);

        input.set(originalValue + epsilon, index);
        float lossPlus = weightedOutputSum(Gelu.forward(input), outputGradient);

        input.set(originalValue - epsilon, index);
        float lossMinus = weightedOutputSum(Gelu.forward(input), outputGradient);

        float numericalGradient = (lossPlus - lossMinus) / (2.0f * epsilon);

        assertEquals(numericalGradient, inputGradient.get(index), 0.02f);
    }

    private static float weightedOutputSum(Tensor output, Tensor gradient) {
        float sum = 0.0f;

        for (int i = 0; i < output.shape(0); i++) {
            sum += output.get(i) * gradient.get(i);
        }

        return sum;
    }
}

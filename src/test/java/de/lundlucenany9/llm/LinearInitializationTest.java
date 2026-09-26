package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LinearInitializationTest {

    @Test
    void initializesWeightsWithCorrectShape() {
        Linear linear = new Linear(4, 3);

        assertEquals(2, linear.getWeights().rank());
        assertEquals(4, linear.getWeights().shape(0));
        assertEquals(3, linear.getWeights().shape(1));
    }

    @Test
    void initializesBiasWithCorrectShape() {
        Linear linear = new Linear(4, 3);

        assertEquals(1, linear.getBias().rank());
        assertEquals(3, linear.getBias().shape(0));
    }

    @Test
    void initializesBiasWithZeros() {
        Linear linear = new Linear(4, 3);

        for (int i = 0; i < 3; i++) {
            assertEquals(0.0f, linear.getBias().get(i));
        }
    }

    @Test
    void initializesWeightsWithinXavierRange() {
        int inputSize = 4;
        int outputSize = 3;
        Linear linear = new Linear(inputSize, outputSize);

        float limit = (float) Math.sqrt(6.0 / (inputSize + outputSize));
        Tensor weights = linear.getWeights();

        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < outputSize; j++) {
                float value = weights.get(i, j);
                assertTrue(value >= -limit && value <= limit);
            }
        }
    }
}

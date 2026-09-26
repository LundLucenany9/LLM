package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LayerNormTest {

    @Test
    void backwardReturnsCorrectInputGradientShape() {
        LayerNorm layerNorm = new LayerNorm(4);
        Tensor input = new Tensor(2, 4);
        Tensor outputGradient = new Tensor(2, 4);

        Tensor inputGradient = layerNorm.backward(input, outputGradient);

        assertEquals(2, inputGradient.rank());
        assertEquals(2, inputGradient.shape(0));
        assertEquals(4, inputGradient.shape(1));
    }

    @Test
    void backwardProducesCorrectParameterGradientShapes() {
        LayerNorm layerNorm = new LayerNorm(4);
        Tensor input = new Tensor(2, 4);
        Tensor outputGradient = new Tensor(2, 4);

        layerNorm.backward(input, outputGradient);

        assertEquals(1, layerNorm.getGammaGradient().rank());
        assertEquals(4, layerNorm.getGammaGradient().shape(0));
        assertEquals(1, layerNorm.getBetaGradient().rank());
        assertEquals(4, layerNorm.getBetaGradient().shape(0));
    }

    @Test
    void backwardProducesCorrectBetaGradient() {
        LayerNorm layerNorm = new LayerNorm(2);
        Tensor input = new Tensor(1, 2);
        Tensor outputGradient = new Tensor(1, 2);

        outputGradient.set(2.0f, 0, 0);
        outputGradient.set(3.0f, 0, 1);

        layerNorm.backward(input, outputGradient);

        assertEquals(2.0f, layerNorm.getBetaGradient().get(0), 0.0001f);
        assertEquals(3.0f, layerNorm.getBetaGradient().get(1), 0.0001f);
    }

    @Test
    void backwardMatchesNumericalInputGradient() {
        LayerNorm layerNorm = new LayerNorm(3);

        Tensor input = new Tensor(2, 3);
        input.set(1.0f, 0, 0);
        input.set(2.0f, 0, 1);
        input.set(4.0f, 0, 2);
        input.set(-1.0f, 1, 0);
        input.set(3.0f, 1, 1);
        input.set(2.0f, 1, 2);

        Tensor outputGradient = new Tensor(2, 3);
        outputGradient.set(1.0f, 0, 0);
        outputGradient.set(-2.0f, 0, 1);
        outputGradient.set(0.5f, 0, 2);
        outputGradient.set(2.0f, 1, 0);
        outputGradient.set(1.0f, 1, 1);
        outputGradient.set(-1.5f, 1, 2);

        layerNorm.backward(input, outputGradient);

        float epsilon = 0.01f;
        float originalValue = input.get(0, 1);

        input.set(originalValue + epsilon, 0, 1);
        float lossPlus = weightedOutputSum(layerNorm.forward(input), outputGradient);

        input.set(originalValue - epsilon, 0, 1);
        float lossMinus = weightedOutputSum(layerNorm.forward(input), outputGradient);

        input.set(originalValue, 0, 1);

        float numericalGradient = (lossPlus - lossMinus) / (2.0f * epsilon);

        assertEquals(
                numericalGradient,
                layerNorm.getInputGradient().get(0, 1),
                0.02f
        );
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

    @Test
    void initializesParametersWithCorrectShape() {
        LayerNorm layerNorm = new LayerNorm(4);

        assertEquals(1, layerNorm.getGamma().rank());
        assertEquals(4, layerNorm.getGamma().shape(0));
        assertEquals(1, layerNorm.getBeta().rank());
        assertEquals(4, layerNorm.getBeta().shape(0));
    }

    @Test
    void initializesGammaWithOnes() {
        LayerNorm layerNorm = new LayerNorm(4);

        for (int i = 0; i < 4; i++) {
            assertEquals(1.0f, layerNorm.getGamma().get(i));
        }
    }

    @Test
    void initializesBetaWithZeros() {
        LayerNorm layerNorm = new LayerNorm(4);

        for (int i = 0; i < 4; i++) {
            assertEquals(0.0f, layerNorm.getBeta().get(i));
        }
    }

    @Test
    void normalizesInputToMeanZeroAndVarianceOne() {
        LayerNorm layerNorm = new LayerNorm(3);

        Tensor input = new Tensor(1, 3);
        input.set(1.0f, 0, 0);
        input.set(2.0f, 0, 1);
        input.set(3.0f, 0, 2);

        Tensor output = layerNorm.forward(input);

        float mean = (output.get(0, 0) + output.get(0, 1) + output.get(0, 2)) / 3.0f;
        float variance = 0.0f;

        for (int i = 0; i < 3; i++) {
            float difference = output.get(0, i) - mean;
            variance += difference * difference;
        }
        variance /= 3.0f;

        assertEquals(0.0f, mean, 0.0001f);
        assertEquals(1.0f, variance, 0.0001f);
    }

    @Test
    void forwardSupportsMultipleInputs() {
        LayerNorm layerNorm = new LayerNorm(2);

        Tensor input = new Tensor(2, 2);
        input.set(1.0f, 0, 0);
        input.set(3.0f, 0, 1);
        input.set(2.0f, 1, 0);
        input.set(6.0f, 1, 1);

        Tensor output = layerNorm.forward(input);

        assertEquals(-1.0f, output.get(0, 0), 0.0001f);
        assertEquals(1.0f, output.get(0, 1), 0.0001f);
        assertEquals(-1.0f, output.get(1, 0), 0.0001f);
        assertEquals(1.0f, output.get(1, 1), 0.0001f);
    }

    @Test
    void forwardRejectsWrongInputSize() {
        LayerNorm layerNorm = new LayerNorm(3);
        Tensor input = new Tensor(1, 4);

        assertThrows(IllegalArgumentException.class, () -> layerNorm.forward(input));
    }
}

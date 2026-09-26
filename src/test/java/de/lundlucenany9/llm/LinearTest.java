package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LinearTest {

    @Test
    void backwardMatchesNumericalWeightAndBiasGradients() {
        Linear linear = new Linear(2, 2);

        Tensor weights = new Tensor(2, 2);
        weights.set(1.0f, 0, 0);
        weights.set(2.0f, 0, 1);
        weights.set(3.0f, 1, 0);
        weights.set(4.0f, 1, 1);
        linear.setWeights(weights);

        Tensor bias = new Tensor(2);
        bias.set(0.5f, 0);
        bias.set(-0.5f, 1);
        linear.setBias(bias);

        Tensor input = new Tensor(2, 2);
        input.set(1.5f, 0, 0);
        input.set(-2.0f, 0, 1);
        input.set(0.5f, 1, 0);
        input.set(3.0f, 1, 1);

        Tensor outputGradient = new Tensor(2, 2);
        outputGradient.set(1.0f, 0, 0);
        outputGradient.set(-2.0f, 0, 1);
        outputGradient.set(0.5f, 1, 0);
        outputGradient.set(3.0f, 1, 1);

        linear.backward(input, outputGradient);

        float epsilon = 0.01f;

        float originalWeight = linear.getWeights().get(0, 1);
        linear.getWeights().set(originalWeight + epsilon, 0, 1);
        float lossPlusWeight = weightedOutputSum(linear.forward(input), outputGradient);
        linear.getWeights().set(originalWeight - epsilon, 0, 1);
        float lossMinusWeight = weightedOutputSum(linear.forward(input), outputGradient);
        linear.getWeights().set(originalWeight, 0, 1);

        float numericalWeightGradient =
                (lossPlusWeight - lossMinusWeight) / (2.0f * epsilon);

        float originalBias = linear.getBias().get(1);
        linear.getBias().set(originalBias + epsilon, 1);
        float lossPlusBias = weightedOutputSum(linear.forward(input), outputGradient);
        linear.getBias().set(originalBias - epsilon, 1);
        float lossMinusBias = weightedOutputSum(linear.forward(input), outputGradient);
        linear.getBias().set(originalBias, 1);

        float numericalBiasGradient =
                (lossPlusBias - lossMinusBias) / (2.0f * epsilon);

        assertEquals(
                numericalWeightGradient,
                linear.getWeightGradient().get(0, 1),
                0.01f
        );
        assertEquals(
                numericalBiasGradient,
                linear.getBiasGradient().get(1),
                0.01f
        );
    }

    private float weightedOutputSum(Tensor output, Tensor outputGradient) {
        float sum = 0.0f;

        for (int row = 0; row < output.shape(0); row++) {
            for (int column = 0; column < output.shape(1); column++) {
                sum += output.get(row, column) * outputGradient.get(row, column);
            }
        }

        return sum;
    }

    @Test
    void backwardReturnsCorrectInputGradientShape() {
        Linear linear = new Linear(3, 2);
        Tensor input = new Tensor(4, 3);
        Tensor outputGradient = new Tensor(4, 2);

        Tensor inputGradient = linear.backward(input, outputGradient);

        assertEquals(2, inputGradient.rank());
        assertEquals(4, inputGradient.shape(0));
        assertEquals(3, inputGradient.shape(1));
    }

    @Test
    void backwardProducesCorrectWeightGradientShape() {
        Linear linear = new Linear(3, 2);
        Tensor input = new Tensor(4, 3);
        Tensor outputGradient = new Tensor(4, 2);

        linear.backward(input, outputGradient);

        Tensor weightGradient = linear.getWeightGradient();

        assertEquals(2, weightGradient.rank());
        assertEquals(3, weightGradient.shape(0));
        assertEquals(2, weightGradient.shape(1));
    }

    @Test
    void backwardProducesCorrectBiasGradient() {
        Linear linear = new Linear(2, 2);
        Tensor input = new Tensor(2, 2);
        Tensor outputGradient = new Tensor(2, 2);

        outputGradient.set(1.0f, 0, 0);
        outputGradient.set(2.0f, 0, 1);
        outputGradient.set(3.0f, 1, 0);
        outputGradient.set(4.0f, 1, 1);

        linear.backward(input, outputGradient);

        Tensor biasGradient = linear.getBiasGradient();

        assertEquals(4.0f, biasGradient.get(0), 0.0001f);
        assertEquals(6.0f, biasGradient.get(1), 0.0001f);
    }


    @Test
    void forwardProducesCorrectResult() {
        Linear linear = new Linear(2, 3);

        linear.setWeights(new Tensor(2, 3));
        linear.setBias(new Tensor(3));

        linear.getWeights().set(1.0f, 0, 0);
        linear.getWeights().set(2.0f, 0, 1);
        linear.getWeights().set(3.0f, 0, 2);
        linear.getWeights().set(4.0f, 1, 0);
        linear.getWeights().set(5.0f, 1, 1);
        linear.getWeights().set(6.0f, 1, 2);

        linear.getBias().set(10.0f, 0);
        linear.getBias().set(20.0f, 1);
        linear.getBias().set(30.0f, 2);

        Tensor input = new Tensor(1, 2);
        input.set(2.0f, 0, 0);
        input.set(3.0f, 0, 1);

        Tensor output = linear.forward(input);

        assertEquals(24.0f, output.get(0, 0));
        assertEquals(39.0f, output.get(0, 1));
        assertEquals(54.0f, output.get(0, 2));
    }

    @Test
    void forwardSupportsMultipleInputs() {
        Linear linear = new Linear(2, 2);

        linear.setWeights(new Tensor(2, 2));
        linear.setBias(new Tensor(2));

        linear.getWeights().set(1.0f, 0, 0);
        linear.getWeights().set(2.0f, 0, 1);
        linear.getWeights().set(3.0f, 1, 0);
        linear.getWeights().set(4.0f, 1, 1);

        linear.getBias().set(1.0f, 0);
        linear.getBias().set(2.0f, 1);

        Tensor input = new Tensor(2, 2);
        input.set(1.0f, 0, 0);
        input.set(2.0f, 0, 1);
        input.set(3.0f, 1, 0);
        input.set(4.0f, 1, 1);

        Tensor output = linear.forward(input);

        assertEquals(8.0f, output.get(0, 0));
        assertEquals(12.0f, output.get(0, 1));
        assertEquals(16.0f, output.get(1, 0));
        assertEquals(24.0f, output.get(1, 1));
    }

    @Test
    void forwardRejectsWrongInputSize() {
        Linear linear = new Linear(2, 3);
        Tensor input = new Tensor(1, 4);

        assertThrows(IllegalArgumentException.class, () -> linear.forward(input));
    }
}

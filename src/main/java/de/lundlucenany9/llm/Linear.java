package de.lundlucenany9.llm;

import java.util.Random;

public class Linear {

    private final int inputSize;
    private final int outputSize;
    private Tensor weights;
    private Tensor bias;
    private Tensor weightGradient;
    private Tensor biasGradient;

    public Linear(int inputSize, int outputSize) {
        if (inputSize <= 0 || outputSize <= 0) {
            throw new IllegalArgumentException("Layer sizes must be greater than zero");
        }

        this.inputSize = inputSize;
        this.outputSize = outputSize;

        this.weights = new Tensor(inputSize, outputSize);
        this.bias = new Tensor(outputSize);

        initializeWeights();
    }

    private void initializeWeights() {
        Random random = new Random();
        float limit = (float) Math.sqrt(6.0 / (inputSize + outputSize));

        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < outputSize; j++) {
                float value = -limit + random.nextFloat() * (2.0f * limit);
                weights.set(value, i, j);
            }
        }
    }

    public Tensor forward(Tensor input) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException("Linear input must be 2D");
        }

        if (input.shape(1) != inputSize) {
            throw new IllegalArgumentException("Input size does not match layer input size");
        }

        if (weights == null || bias == null) {
            throw new IllegalStateException("Weights and bias must be set before forward");
        }

        return input.matmul(weights).add(bias);
    }

    public Tensor backward(Tensor input, Tensor outputGradient) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException("Linear input must be 2D");
        }

        if (input.shape(1) != inputSize) {
            throw new IllegalArgumentException("Input size does not match layer input size");
        }

        if (outputGradient.rank() != 2) {
            throw new IllegalArgumentException("Output gradient must be 2D");
        }

        if (outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != outputSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        Tensor inputGradient = outputGradient.matmul(weights.transpose());
        weightGradient = input.transpose().matmul(outputGradient);
        biasGradient = new Tensor(outputSize);

        for (int row = 0; row < outputGradient.shape(0); row++) {
            for (int output = 0; output < outputSize; output++) {
                biasGradient.set(
                        biasGradient.get(output) + outputGradient.get(row, output),
                        output
                );
            }
        }

        return inputGradient;
    }

    public Tensor getWeightGradient() {
        if (weightGradient == null) {
            throw new IllegalStateException("No weight gradient has been calculated yet");
        }
        return weightGradient;
    }

    public Tensor getBiasGradient() {
        if (biasGradient == null) {
            throw new IllegalStateException("No bias gradient has been calculated yet");
        }
        return biasGradient;
    }

    public void setWeights(Tensor weights) {
        if (weights.rank() != 2
                || weights.shape(0) != inputSize
                || weights.shape(1) != outputSize) {
            throw new IllegalArgumentException("Weights have incorrect shape");
        }

        this.weights = weights;
    }

    public void setBias(Tensor bias) {
        if (bias.rank() != 1 || bias.shape(0) != outputSize) {
            throw new IllegalArgumentException("Bias has incorrect shape");
        }

        this.bias = bias;
    }

    public Tensor getWeights() {
        return weights;
    }

    public Tensor getBias() {
        return bias;
    }

    public Tensor[] getParameters() {
        return new Tensor[]{weights, bias};
    }

    public Tensor[] getParameterGradients() {
        if (weightGradient == null || biasGradient == null) {
            throw new IllegalStateException("No parameter gradients have been calculated yet");
        }

        return new Tensor[]{weightGradient, biasGradient};
    }
}

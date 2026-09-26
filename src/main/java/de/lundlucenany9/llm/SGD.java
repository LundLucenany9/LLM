package de.lundlucenany9.llm;

import java.util.Arrays;

public class SGD implements Optimizer {

    private final float learningRate;

    public SGD(float learningRate) {
        if (learningRate <= 0.0f) {
            throw new IllegalArgumentException(
                    "Learning rate must be greater than zero"
            );
        }

        this.learningRate = learningRate;
    }

    public void step(Tensor[] parameters, Tensor[] gradients) {
        if (parameters == null || gradients == null) {
            throw new IllegalArgumentException(
                    "Parameters and gradients must not be null"
            );
        }

        if (parameters.length != gradients.length) {
            throw new IllegalArgumentException(
                    "Parameters and gradients must have the same length"
            );
        }

        for (int i = 0; i < parameters.length; i++) {
            Tensor parameter = parameters[i];
            Tensor gradient = gradients[i];

            if (!Arrays.equals(parameter.shape(), gradient.shape())) {
                throw new IllegalArgumentException(
                        "Parameter and gradient must have the same shape"
                );
            }

            for (int j = 0; j < parameter.size(); j++) {
                parameter.setFlat(
                        parameter.getFlat(j) - learningRate * gradient.getFlat(j),
                        j
                );
            }
        }
    }
}
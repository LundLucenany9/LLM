package de.lundlucenany9.llm;

public class LayerNorm {

    private final int size;
    private final float epsilon;
    private final Tensor gamma;
    private final Tensor beta;
    private Tensor inputGradient;
    private Tensor gammaGradient;
    private Tensor betaGradient;

    public LayerNorm(int size) {
        this(size, 1e-5f);
    }

    public LayerNorm(int size, float epsilon) {
        if (size <= 0) {
            throw new IllegalArgumentException("LayerNorm size must be greater than zero");
        }

        if (epsilon <= 0.0f) {
            throw new IllegalArgumentException("Epsilon must be greater than zero");
        }

        this.size = size;
        this.epsilon = epsilon;
        this.gamma = new Tensor(size);
        this.beta = new Tensor(size);

        gamma.fill(1.0f);
        beta.fill(0.0f);
    }

    public Tensor forward(Tensor input) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException("LayerNorm input must be 2D");
        }

        if (input.shape(1) != size) {
            throw new IllegalArgumentException("Input size does not match LayerNorm size");
        }

        Tensor output = new Tensor(input.shape());

        for (int row = 0; row < input.shape(0); row++) {
            float mean = 0.0f;

            for (int i = 0; i < size; i++) {
                mean += input.get(row, i);
            }
            mean /= size;

            float variance = 0.0f;

            for (int i = 0; i < size; i++) {
                float difference = input.get(row, i) - mean;
                variance += difference * difference;
            }
            variance /= size;

            float denominator = (float) Math.sqrt(variance + epsilon);

            for (int i = 0; i < size; i++) {
                float normalized = (input.get(row, i) - mean) / denominator;
                float value = normalized * gamma.get(i) + beta.get(i);
                output.set(value, row, i);
            }
        }

        return output;
    }

    public Tensor backward(Tensor input, Tensor outputGradient) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException("LayerNorm input must be 2D");
        }

        if (input.shape(1) != size) {
            throw new IllegalArgumentException("Input size does not match LayerNorm size");
        }

        if (outputGradient.rank() != 2
                || outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != size) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        inputGradient = new Tensor(input.shape());
        gammaGradient = new Tensor(size);
        betaGradient = new Tensor(size);

        for (int row = 0; row < input.shape(0); row++) {
            float mean = 0.0f;
            for (int i = 0; i < size; i++) {
                mean += input.get(row, i);
            }
            mean /= size;

            float variance = 0.0f;
            for (int i = 0; i < size; i++) {
                float difference = input.get(row, i) - mean;
                variance += difference * difference;
            }
            variance /= size;

            float inverseStd = 1.0f / (float) Math.sqrt(variance + epsilon);

            float sumGradient = 0.0f;
            float sumGradientTimesNormalized = 0.0f;

            for (int i = 0; i < size; i++) {
                float normalized = (input.get(row, i) - mean) * inverseStd;
                float gradient = outputGradient.get(row, i);

                gammaGradient.set(
                        gammaGradient.get(i) + gradient * normalized,
                        i
                );
                betaGradient.set(
                        betaGradient.get(i) + gradient,
                        i
                );

                float scaledGradient = gradient * gamma.get(i);
                sumGradient += scaledGradient;
                sumGradientTimesNormalized += scaledGradient * normalized;
            }

            for (int i = 0; i < size; i++) {
                float normalized = (input.get(row, i) - mean) * inverseStd;
                float scaledGradient = outputGradient.get(row, i) * gamma.get(i);

                float gradient = (inverseStd / size)
                        * (size * scaledGradient
                        - sumGradient
                        - normalized * sumGradientTimesNormalized
                                * variance * inverseStd * inverseStd);

                inputGradient.set(gradient, row, i);
            }
        }

        return inputGradient;
    }

    public Tensor getInputGradient() {
        if (inputGradient == null) {
            throw new IllegalStateException("No input gradient has been calculated yet");
        }
        return inputGradient;
    }

    public Tensor getGammaGradient() {
        if (gammaGradient == null) {
            throw new IllegalStateException("No gamma gradient has been calculated yet");
        }
        return gammaGradient;
    }

    public Tensor getBetaGradient() {
        if (betaGradient == null) {
            throw new IllegalStateException("No beta gradient has been calculated yet");
        }
        return betaGradient;
    }

    public Tensor getGamma() {
        return gamma;
    }

    public Tensor getBeta() {
        return beta;
    }

    float getEpsilon() {
        return epsilon;
    }

    public Tensor[] getParameters() {
        return new Tensor[]{gamma, beta};
    }

    public Tensor[] getParameterGradients() {
        if (gammaGradient == null || betaGradient == null) {
            throw new IllegalStateException("No parameter gradients have been calculated yet");
        }

        return new Tensor[]{gammaGradient, betaGradient};
    }
}

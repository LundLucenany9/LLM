package de.lundlucenany9.llm;

public class Adam implements Optimizer {

    private final float learningRate;
    private final float beta1;
    private final float beta2;
    private final float epsilon;

    private Tensor[] firstMoments;
    private Tensor[] secondMoments;
    private int step;

    public Adam(float learningRate) {
        this(learningRate, 0.9f, 0.999f, 1e-8f);
    }

    public Adam(float learningRate, float beta1, float beta2, float epsilon) {
        if (learningRate <= 0.0f) {
            throw new IllegalArgumentException("Learning rate must be greater than zero");
        }
        if (beta1 < 0.0f || beta1 >= 1.0f) {
            throw new IllegalArgumentException("Beta1 must be in [0, 1)");
        }
        if (beta2 < 0.0f || beta2 >= 1.0f) {
            throw new IllegalArgumentException("Beta2 must be in [0, 1)");
        }
        if (epsilon <= 0.0f) {
            throw new IllegalArgumentException("Epsilon must be greater than zero");
        }

        this.learningRate = learningRate;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    public void step(Tensor[] parameters, Tensor[] gradients) {
        if (parameters == null || gradients == null) {
            throw new IllegalArgumentException("Parameters and gradients must not be null");
        }
        if (parameters.length != gradients.length) {
            throw new IllegalArgumentException("Parameters and gradients must have the same length");
        }

        if (firstMoments == null) {
            firstMoments = new Tensor[parameters.length];
            secondMoments = new Tensor[parameters.length];
            for (int i = 0; i < parameters.length; i++) {
                firstMoments[i] = new Tensor(parameters[i].shape());
                secondMoments[i] = new Tensor(parameters[i].shape());
            }
        } else if (firstMoments.length != parameters.length) {
            throw new IllegalArgumentException("Parameter count must not change");
        }

        step++;

        float biasCorrection1 = 1.0f - (float) Math.pow(beta1, step);
        float biasCorrection2 = 1.0f - (float) Math.pow(beta2, step);

        for (int i = 0; i < parameters.length; i++) {
            Tensor parameter = parameters[i];
            Tensor gradient = gradients[i];
            Tensor firstMoment = firstMoments[i];
            Tensor secondMoment = secondMoments[i];

            if (!parameter.hasSameShape(gradient)) {
                throw new IllegalArgumentException("Parameter and gradient must have the same shape");
            }

            for (int j = 0; j < parameter.size(); j++) {
                float g = gradient.getFlat(j);
                float m = beta1 * firstMoment.getFlat(j) + (1.0f - beta1) * g;
                float v = beta2 * secondMoment.getFlat(j) + (1.0f - beta2) * g * g;

                firstMoment.setFlat(m, j);
                secondMoment.setFlat(v, j);

                float mHat = m / biasCorrection1;
                float vHat = v / biasCorrection2;

                parameter.setFlat(
                        parameter.getFlat(j) - learningRate * mHat / ((float) Math.sqrt(vHat) + epsilon),
                        j
                );
            }
        }
    }
}

package de.lundlucenany9.llm;

public final class CudaAdam implements CudaOptimizer {
    private final float learningRate;
    private final float beta1;
    private final float beta2;
    private final float epsilon;
    private CudaTensor[] firstMoments;
    private CudaTensor[] secondMoments;
    private int step;
    private boolean closed;


    public CudaAdam(float learningRate) {
        this(learningRate, 0.9f, 0.999f, 1e-8f);
    }

    public CudaAdam(float learningRate, float beta1, float beta2, float epsilon) {
        if (learningRate <= 0.0f || beta1 < 0.0f || beta1 >= 1.0f
                || beta2 < 0.0f || beta2 >= 1.0f || epsilon <= 0.0f) {
            throw new IllegalArgumentException("Invalid Adam parameters");
        }
        this.learningRate = learningRate;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    public void step(CudaTensor[] parameters, CudaTensor[] gradients) {
        if (closed) {
            throw new IllegalStateException("Optimizer is closed");
        }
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

        initializeMoments(parameters);

        this.step++;

        float biasCorrection1 = 1.0f - (float) Math.pow(beta1, step);
        float biasCorrection2 = 1.0f - (float) Math.pow(beta2, step);

        for (int i = 0; i < parameters.length; i++) {
            CudaTensor parameter = parameters[i];
            CudaTensor gradient = gradients[i];

            if (parameter == null || gradient == null) {
                throw new IllegalArgumentException("Parameters and gradients must not contain null");
            }
            if (!parameter.hasSameShape(gradient)) {
                throw new IllegalArgumentException(
                        "Parameter and gradient must have the same shape"
                );
            }

            CudaKernels.adamStep(
                    parameter.rawDevicePointer(),
                    gradient.rawDevicePointer(),
                    firstMoments[i].rawDevicePointer(),
                    secondMoments[i].rawDevicePointer(),
                    parameter.size(),
                    learningRate,
                    beta1,
                    beta2,
                    epsilon,
                    biasCorrection1,
                    biasCorrection2
            );
        }
    }

    float getLearningRate() { return learningRate; }
    float getBeta1() { return beta1; }
    float getBeta2() { return beta2; }
    float getEpsilon() { return epsilon; }
    int getStep() { return step; }

    CudaTensor[] getFirstMoments() {
        return firstMoments == null ? null : firstMoments.clone();
    }

    CudaTensor[] getSecondMoments() {
        return secondMoments == null ? null : secondMoments.clone();
    }

    void restoreState(int step, CudaTensor[] firstMoments, CudaTensor[] secondMoments) {
        if (step < 0) throw new IllegalArgumentException("Step must not be negative");
        if (firstMoments == null || secondMoments == null
                || firstMoments.length != secondMoments.length) {
            throw new IllegalArgumentException("Invalid Adam state");
        }
        if (this.firstMoments != null || this.secondMoments != null) {
            throw new IllegalStateException("Adam state has already been initialized");
        }
        this.step = step;
        this.firstMoments = firstMoments.clone();
        this.secondMoments = secondMoments.clone();
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;

        if (firstMoments != null) {
            for (CudaTensor moment : firstMoments) {
                if (moment != null) {
                    moment.close();
                }
            }
        }
        if (secondMoments != null) {
            for (CudaTensor moment : secondMoments) {
                if (moment != null) {
                    moment.close();
                }
            }
        }

        firstMoments = null;
        secondMoments = null;
    }

    private void initializeMoments(CudaTensor[] parameters) {
        if (firstMoments == null) {
            firstMoments = new CudaTensor[parameters.length];
            secondMoments = new CudaTensor[parameters.length];

            for (int i = 0; i < parameters.length; i++) {
                if (parameters[i] == null) {
                    throw new IllegalArgumentException("Parameters must not contain null");
                }
                firstMoments[i] = new CudaTensor(new Tensor(parameters[i].shape()));
                secondMoments[i] = new CudaTensor(new Tensor(parameters[i].shape()));
            }
            return;
        }

        if (firstMoments.length != parameters.length) {
            throw new IllegalArgumentException("Parameter count must not change");
        }

        for (int i = 0; i < parameters.length; i++) {
            if (parameters[i] == null) {
                throw new IllegalArgumentException("Parameters must not contain null");
            }
            if (!firstMoments[i].hasSameShape(parameters[i])) {
                throw new IllegalArgumentException("Parameter shapes must not change");
            }
        }
    }
}

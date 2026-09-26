package de.lundlucenany9.llm;

public final class CudaSGD implements CudaOptimizer {
    private final float learningRate;
    public CudaSGD(float learningRate) {
        if (learningRate <= 0) throw new IllegalArgumentException("Learning rate must be greater than zero");
        this.learningRate = learningRate;
    }
    public void step(CudaTensor[] parameters, CudaTensor[] gradients) {
        if (parameters == null || gradients == null || parameters.length != gradients.length)
            throw new IllegalArgumentException("Parameters and gradients must have the same length");
        for (int i = 0; i < parameters.length; i++) {
            if (!java.util.Arrays.equals(parameters[i].shape(), gradients[i].shape()))
                throw new IllegalArgumentException("Parameter and gradient must have the same shape");
            try (CudaTensor update = gradients[i].multiply(learningRate)) {
                parameters[i].subtractInPlace(update);
            }
        }
    }
}
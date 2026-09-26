package de.lundlucenany9.llm;

public final class CudaLinear implements AutoCloseable {

    private final int inputSize;
    private final int outputSize;
    private CudaTensor weights;
    private CudaTensor bias;
    private CudaTensor weightGradient;
    private CudaTensor biasGradient;
    private boolean closed;

    public CudaLinear(int inputSize, int outputSize) {
        if (inputSize <= 0 || outputSize <= 0) {
            throw new IllegalArgumentException("Layer sizes must be greater than zero");
        }

        this.inputSize = inputSize;
        this.outputSize = outputSize;
    }

    public CudaLinear(Linear linear) {
        if (linear == null) {
            throw new IllegalArgumentException("Linear layer must not be null");
        }

        this.inputSize = linear.getWeights().shape(0);
        this.outputSize = linear.getWeights().shape(1);
        this.weights = new CudaTensor(linear.getWeights());
        this.bias = new CudaTensor(linear.getBias());
    }

    public CudaTensor forward(CudaTensor input) {
        ensureOpen();
        validateInput(input);
        requireParameters();

        CudaTensor result = input.matmul(weights);
        CudaKernels.addBias(result.rawDevicePointer(), bias.rawDevicePointer(), result.shape(0), outputSize);
        return result;
    }

    void forwardInto(CudaTensor input, CudaTensor output) {
        ensureOpen();
        validateInput(input);
        requireParameters();
        if (output == null || output.rank() != 2
                || output.shape(0) != input.shape(0)
                || output.shape(1) != outputSize) {
            throw new IllegalArgumentException("Output has incorrect shape");
        }
        CudaBlas.matmulInto(input, weights, output);
        CudaKernels.addBias(output.rawDevicePointer(), bias.rawDevicePointer(), output.shape(0), outputSize);
    }

    public CudaTensor backward(CudaTensor input, CudaTensor outputGradient) {
        ensureOpen();
        validateInput(input);

        if (outputGradient == null) {
            throw new IllegalArgumentException("Output gradient must not be null");
        }
        if (outputGradient.rank() != 2) {
            throw new IllegalArgumentException("Output gradient must be 2D");
        }
        if (outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != outputSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }
        requireParameters();

        closeTensor(weightGradient);
        closeTensor(biasGradient);

        try (CudaTensor weightsTranspose = weights.transpose();
             CudaTensor inputTranspose = input.transpose()) {

            CudaTensor inputGradient = outputGradient.matmul(weightsTranspose);
            weightGradient = inputTranspose.matmul(outputGradient);

            biasGradient = CudaTensor.allocate(outputSize);
            CudaKernels.sumColumns(
                    outputGradient.rawDevicePointer(),
                    biasGradient.rawDevicePointer(),
                    outputGradient.shape(0),
                    outputSize
            );

            return inputGradient;
        }
    }

    public CudaTensor[] getParameters() { ensureOpen(); requireParameters(); return new CudaTensor[]{weights,bias}; }
    public CudaTensor[] getParameterGradients() { ensureOpen(); requireWeightGradient(); requireBiasGradient(); return new CudaTensor[]{weightGradient,biasGradient}; }

    public CudaTensor getWeightGradient() {
        ensureOpen();
        requireWeightGradient();
        return weightGradient;
    }

    public CudaTensor getBiasGradient() {
        ensureOpen();
        requireBiasGradient();
        return biasGradient;
    }

    public void setWeights(CudaTensor weights) {
        ensureOpen();
        if (weights == null || weights.rank() != 2
                || weights.shape(0) != inputSize
                || weights.shape(1) != outputSize) {
            throw new IllegalArgumentException("Weights have incorrect shape");
        }

        replaceWeights(weights);
    }

    public void setBias(CudaTensor bias) {
        ensureOpen();
        if (bias == null || bias.rank() != 1 || bias.shape(0) != outputSize) {
            throw new IllegalArgumentException("Bias has incorrect shape");
        }

        replaceBias(bias);
    }

    public CudaTensor getWeights() {
        ensureOpen();
        requireWeights();
        return weights;
    }

    public CudaTensor getBias() {
        ensureOpen();
        requireBias();
        return bias;
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }

        closed = true;
        closeTensor(weights);
        closeTensor(bias);
        closeTensor(weightGradient);
        closeTensor(biasGradient);
        weights = null;
        bias = null;
        weightGradient = null;
        biasGradient = null;
    }

    private void validateInput(CudaTensor input) {
        if (input == null) {
            throw new IllegalArgumentException("Input must not be null");
        }
        if (input.rank() != 2) {
            throw new IllegalArgumentException("Linear input must be 2D");
        }
        if (input.shape(1) != inputSize) {
            throw new IllegalArgumentException("Input size does not match layer input size");
        }
    }

    private void requireParameters() {
        requireWeights();
        requireBias();
    }

    private void replaceWeights(CudaTensor newWeights) {
        CudaTensor copy = newWeights.copy();
        closeTensor(weights);
        weights = copy;
    }

    private void replaceBias(CudaTensor newBias) {
        CudaTensor copy = newBias.copy();
        closeTensor(bias);
        bias = copy;
    }

    private void requireWeights() {
        if (weights == null) {
            throw new IllegalStateException("Weights must be set before access");
        }
    }

    private void requireBias() {
        if (bias == null) {
            throw new IllegalStateException("Bias must be set before access");
        }
    }

    private void requireWeightGradient() {
        if (weightGradient == null) {
            throw new IllegalStateException("No weight gradient has been calculated yet");
        }
    }

    private void requireBiasGradient() {
        if (biasGradient == null) {
            throw new IllegalStateException("No bias gradient has been calculated yet");
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("CudaLinear is already closed");
        }
    }

    private static void closeTensor(CudaTensor tensor) {
        if (tensor != null) {
            tensor.close();
        }
    }
}

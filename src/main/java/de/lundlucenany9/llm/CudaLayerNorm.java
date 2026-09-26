package de.lundlucenany9.llm;

public final class CudaLayerNorm implements AutoCloseable {

    private final int size;
    private final float epsilon;
    private CudaTensor gamma;
    private CudaTensor beta;
    private CudaTensor gammaGradient;
    private CudaTensor betaGradient;
    private boolean closed;

    public CudaLayerNorm(int size) {
        this(new LayerNorm(size));
    }

    public CudaLayerNorm(int size, float epsilon) {
        this(new LayerNorm(size, epsilon));
    }

    public CudaLayerNorm(LayerNorm source) {
        if (source == null) {
            throw new IllegalArgumentException("LayerNorm must not be null");
        }

        this.size = source.getGamma().shape(0);
        this.epsilon = source.getEpsilon();
        this.gamma = new CudaTensor(source.getGamma());
        this.beta = new CudaTensor(source.getBeta());
    }

    public CudaTensor forward(CudaTensor input) {
        ensureOpen();
        validateInput(input);
        requireParameters();

        CudaTensor output = CudaTensor.allocate(input.shape());
        CudaKernels.layerNormForward(
                input.rawDevicePointer(),
                gamma.rawDevicePointer(),
                beta.rawDevicePointer(),
                output.rawDevicePointer(),
                input.shape(0),
                size,
                epsilon
        );
        return output;
    }

    void forwardInto(CudaTensor input, CudaTensor output) {
        ensureOpen();
        validateInput(input);
        requireParameters();
        if (output == null || !output.hasSameShape(input)) throw new IllegalArgumentException("Output has incorrect shape");
        CudaKernels.layerNormForward(input.rawDevicePointer(), gamma.rawDevicePointer(), beta.rawDevicePointer(), output.rawDevicePointer(), input.shape(0), size, epsilon);
    }


    void forwardLinearInto(CudaTensor input, CudaLinear linear, CudaTensor output) {
        ensureOpen();
        validateInput(input);
        if (linear == null || output == null || output.rank() != 2 || output.shape(0) != 1
                || output.shape(1) != linear.getWeights().shape(1)) {
            throw new IllegalArgumentException("Invalid fused LayerNorm/Linear arguments");
        }
        CudaKernels.layerNormLinear(
                input.rawDevicePointer(), gamma.rawDevicePointer(), beta.rawDevicePointer(),
                linear.getWeights().rawDevicePointer(), linear.getBias().rawDevicePointer(),
                output.rawDevicePointer(), size, linear.getWeights().shape(1), epsilon
        );
    }

    public CudaTensor backward(CudaTensor input, CudaTensor outputGradient) {
        ensureOpen();
        validateInput(input);

        if (outputGradient == null || !outputGradient.hasSameShape(input)) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }
        requireParameters();

        closeTensor(gammaGradient);
        closeTensor(betaGradient);

        CudaTensor inputGradient = CudaTensor.allocate(input.shape());
        gammaGradient = CudaTensor.allocate(size);
        betaGradient = CudaTensor.allocate(size);
        CudaKernels.zero(gammaGradient.rawDevicePointer(), size);
        CudaKernels.zero(betaGradient.rawDevicePointer(), size);

        CudaKernels.layerNormBackward(
                input.rawDevicePointer(),
                outputGradient.rawDevicePointer(),
                gamma.rawDevicePointer(),
                inputGradient.rawDevicePointer(),
                input.shape(0),
                size,
                epsilon
        );

        CudaKernels.layerNormParamGrad(
                input.rawDevicePointer(),
                outputGradient.rawDevicePointer(),
                gammaGradient.rawDevicePointer(),
                betaGradient.rawDevicePointer(),
                input.shape(0),
                size
        );

        return inputGradient;
    }

    public CudaTensor getGamma() {
        ensureOpen();
        requireGamma();
        return gamma;
    }

    public CudaTensor getBeta() {
        ensureOpen();
        requireBeta();
        return beta;
    }

    public CudaTensor getGammaGradient() {
        ensureOpen();
        if (gammaGradient == null) {
            throw new IllegalStateException("No gamma gradient has been calculated yet");
        }
        return gammaGradient;
    }

    public CudaTensor getBetaGradient() {
        ensureOpen();
        if (betaGradient == null) {
            throw new IllegalStateException("No beta gradient has been calculated yet");
        }
        return betaGradient;
    }

    public CudaTensor[] getParameters() {
        ensureOpen();
        requireParameters();
        return new CudaTensor[]{gamma, beta};
    }

    public CudaTensor[] getParameterGradients() {
        ensureOpen();
        if (gammaGradient == null || betaGradient == null) {
            throw new IllegalStateException("No parameter gradients have been calculated yet");
        }
        return new CudaTensor[]{gammaGradient, betaGradient};
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }

        closed = true;
        closeTensor(gamma);
        closeTensor(beta);
        closeTensor(gammaGradient);
        closeTensor(betaGradient);
        gamma = null;
        beta = null;
        gammaGradient = null;
        betaGradient = null;
    }

    private void validateInput(CudaTensor input) {
        if (input == null) {
            throw new IllegalArgumentException("Input must not be null");
        }
        if (input.rank() != 2) {
            throw new IllegalArgumentException("LayerNorm input must be 2D");
        }
        if (input.shape(1) != size) {
            throw new IllegalArgumentException("Input size does not match LayerNorm size");
        }
    }

    private void requireParameters() {
        requireGamma();
        requireBeta();
    }

    private void requireGamma() {
        if (gamma == null) {
            throw new IllegalStateException("Gamma must be set before access");
        }
    }

    private void requireBeta() {
        if (beta == null) {
            throw new IllegalStateException("Beta must be set before access");
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("CudaLayerNorm is already closed");
        }
    }

    private static void closeTensor(CudaTensor tensor) {
        if (tensor != null) {
            tensor.close();
        }
    }
}

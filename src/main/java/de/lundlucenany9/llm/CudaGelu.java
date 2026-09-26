package de.lundlucenany9.llm;

public final class CudaGelu {
    private CudaGelu() {}

    public static CudaTensor forward(CudaTensor input) {
        if (input == null) throw new IllegalArgumentException("Input must not be null");

        CudaTensor output = CudaTensor.allocate(input.shape());
        CudaKernels.geluForward(input.rawDevicePointer(), output.rawDevicePointer(), input.size());
        return output;
    }

    static void forwardInto(CudaTensor input, CudaTensor output) {
        if (input == null || output == null) throw new IllegalArgumentException("Input and output must not be null");
        if (!input.hasSameShape(output)) throw new IllegalArgumentException("Output has incorrect shape");
        CudaKernels.geluForward(input.rawDevicePointer(), output.rawDevicePointer(), input.size());
    }

    public static CudaTensor backward(CudaTensor input, CudaTensor outputGradient) {
        if (input == null || outputGradient == null) throw new IllegalArgumentException("Input and output gradient must not be null");

        if (!input.hasSameShape(outputGradient)) throw new IllegalArgumentException("Output gradient has incorrect shape");
        CudaTensor output = CudaTensor.allocate(input.shape());
        CudaKernels.geluBackward(input.rawDevicePointer(), outputGradient.rawDevicePointer(), output.rawDevicePointer(), input.size());
        return output;
    }
}
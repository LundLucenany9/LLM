package de.lundlucenany9.llm;

import jcuda.Pointer;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.JCudaDriver;

public final class CudaCrossEntropyLoss {
    private CudaCrossEntropyLoss() {}

    public static float forward(CudaTensor logits, int[] targets) {
        validate(logits, targets);
        try (DeviceInts ids=new DeviceInts(targets); CudaTensor losses=CudaTensor.allocate(logits.shape(0))) {
            CudaKernels.crossEntropyForward(logits.rawDevicePointer(),ids.pointer,losses.rawDevicePointer(),logits.shape(0),logits.shape(1));
            return losses.mean();
        }
    }

    public static CudaTensor backward(CudaTensor logits, int[] targets) {
        validate(logits, targets);
        try(DeviceInts ids=new DeviceInts(targets)){
            CudaTensor gradient=CudaTensor.allocate(logits.shape());
            CudaKernels.crossEntropyBackward(logits.rawDevicePointer(),ids.pointer,gradient.rawDevicePointer(),logits.shape(0),logits.shape(1));
            return gradient;
        }
    }

    public static Result forwardAndBackward(CudaTensor logits, int[] targets) {
        validate(logits, targets);
        CudaTensor gradient = CudaTensor.allocate(logits.shape());
        try (DeviceInts ids = new DeviceInts(targets);
             CudaTensor losses = CudaTensor.allocate(logits.shape(0))) {
            CudaKernels.crossEntropyForward(logits.rawDevicePointer(), ids.pointer, losses.rawDevicePointer(),
                    logits.shape(0), logits.shape(1));
            float loss = losses.mean();
            CudaKernels.crossEntropyBackward(logits.rawDevicePointer(), ids.pointer, gradient.rawDevicePointer(),
                    logits.shape(0), logits.shape(1));
            return new Result(loss, gradient);
        } catch (RuntimeException | Error e) {
            gradient.close();
            throw e;
        }
    }

    public static final class Result implements AutoCloseable {
        private final float loss;
        private CudaTensor gradient;

        private Result(float loss, CudaTensor gradient) {
            this.loss = loss;
            this.gradient = gradient;
        }

        public float loss() {
            return loss;
        }

        public CudaTensor gradient() {
            if (gradient == null) throw new IllegalStateException("Result is already closed");
            return gradient;
        }

        @Override
        public void close() {
            if (gradient != null) {
                gradient.close();
                gradient = null;
            }
        }
    }

    private static void validate(CudaTensor logits,int[] targets){
        if(logits==null||logits.rank()!=2)throw new IllegalArgumentException("Logits must be a 2D tensor");
        if(targets==null||targets.length!=logits.shape(0))throw new IllegalArgumentException("Number of targets must match sequence length");
        for(int t:targets)if(t<0||t>=logits.shape(1))throw new IllegalArgumentException("Target token is outside the vocabulary");
    }

    private static final class DeviceInts implements AutoCloseable{
        final CUdeviceptr pointer=new CUdeviceptr();
        DeviceInts(int[] values){
            CudaContext.get();
            JCudaDriver.cuMemAlloc(pointer,(long)values.length*Integer.BYTES);
            JCudaDriver.cuMemcpyHtoD(pointer,Pointer.to(values),(long)values.length*Integer.BYTES);
        }
        public void close(){JCudaDriver.cuMemFree(pointer);}
    }
}
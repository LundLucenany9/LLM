package de.lundlucenany9.llm;

import jcuda.Pointer;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.JCudaDriver;

public final class CudaEmbedding implements AutoCloseable {
    private final int vocabularySize;
    private final int embeddingSize;
    private CudaTensor weights;
    private CudaTensor weightGradient;
    private DeviceIds cachedIds;
    private int[] cachedTokenIds;
    private boolean closed;

    public CudaEmbedding(int vocabularySize, int embeddingSize) {
        if (vocabularySize <= 0 || embeddingSize <= 0) throw new IllegalArgumentException("Embedding sizes must be greater than zero");
        this.vocabularySize = vocabularySize;
        this.embeddingSize = embeddingSize;
    }

    public CudaEmbedding(Embedding embedding) {
        if (embedding == null) throw new IllegalArgumentException("Embedding must not be null");
        this.vocabularySize = embedding.getWeights().shape(0);
        this.embeddingSize = embedding.getWeights().shape(1);
        this.weights = new CudaTensor(embedding.getWeights());
    }

    public CudaTensor forward(int[] tokenIds) {
        ensureOpen();
        validateTokenIds(tokenIds);
        requireWeights();
        DeviceIds ids = deviceIds(tokenIds);
        return forwardDevice(ids.pointer, tokenIds.length);
    }

    CudaTensor forwardDevice(CUdeviceptr tokenIds, int length) {
        CudaTensor output = CudaTensor.allocate(length, embeddingSize);
        forwardDeviceInto(tokenIds, length, output);
        return output;
    }

    void forwardDeviceInto(CUdeviceptr tokenIds, int length, CudaTensor output) {
        ensureOpen();
        requireWeights();
        if (tokenIds == null || length <= 0) {
            throw new IllegalArgumentException("Token IDs must be a non-empty device buffer");
        }
        if (output == null || output.rank() != 2 || output.shape(0) != length || output.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output has incorrect shape");
        }
        CudaKernels.embeddingGather(tokenIds, weights.rawDevicePointer(), output.rawDevicePointer(), length, embeddingSize);
    }

    public CudaTensor backward(int[] tokenIds, CudaTensor outputGradient) {
        ensureOpen();
        validateTokenIds(tokenIds);
        if (outputGradient == null || outputGradient.rank() != 2
                || outputGradient.shape(0) != tokenIds.length
                || outputGradient.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }
        requireWeights();
        closeTensor(weightGradient);
        weightGradient = CudaTensor.allocate(vocabularySize, embeddingSize);
        DeviceIds ids = deviceIds(tokenIds);
        CudaKernels.zero(weightGradient.rawDevicePointer(), weightGradient.size());
        CudaKernels.embeddingScatterAdd(ids.pointer, outputGradient.rawDevicePointer(),
                weightGradient.rawDevicePointer(), tokenIds.length, embeddingSize, vocabularySize);
        return weightGradient;
    }

    public CudaTensor getWeights() { ensureOpen(); requireWeights(); return weights; }
    public CudaTensor getWeightGradient() {
        ensureOpen();
        if (weightGradient == null) throw new IllegalStateException("No weight gradient has been calculated yet");
        return weightGradient;
    }

    public void setWeights(CudaTensor newWeights) {
        ensureOpen();
        if (newWeights == null || newWeights.rank() != 2 || newWeights.shape(0) != vocabularySize || newWeights.shape(1) != embeddingSize)
            throw new IllegalArgumentException("Weights have incorrect shape");
        CudaTensor copy = newWeights.copy();
        closeTensor(weights);
        weights = copy;
    }

    @Override public void close() {
        if (closed) return;
        closed = true;
        closeTensor(weights);
        closeTensor(weightGradient);
        if (cachedIds != null) cachedIds.close();
        weights = null;
        weightGradient = null;
        cachedIds = null;
        cachedTokenIds = null;
    }

    private void validateTokenIds(int[] tokenIds) {
        if (tokenIds == null || tokenIds.length == 0) throw new IllegalArgumentException("Token IDs must not be empty");
        for (int tokenId : tokenIds) if (tokenId < 0 || tokenId >= vocabularySize)
            throw new IllegalArgumentException("Token ID is outside the vocabulary");
    }
    private void requireWeights() { if (weights == null) throw new IllegalStateException("Weights must be set before access"); }
    private void ensureOpen() { if (closed) throw new IllegalStateException("CudaEmbedding is already closed"); }
    private DeviceIds deviceIds(int[] tokenIds) {
        if (cachedIds == null || cachedTokenIds != tokenIds) {
            if (cachedIds != null) cachedIds.close();
            cachedIds = new DeviceIds(tokenIds);
            cachedTokenIds = tokenIds;
        }
        return cachedIds;
    }
    private static void closeTensor(CudaTensor tensor) { if (tensor != null) tensor.close(); }

    private static final class DeviceIds implements AutoCloseable {
        private final CUdeviceptr pointer = new CUdeviceptr();
        DeviceIds(int[] ids) {
            CudaContext.get();
            JCudaDriver.cuMemAlloc(pointer, (long) ids.length * Integer.BYTES);
            JCudaDriver.cuMemcpyHtoD(pointer, Pointer.to(ids), (long) ids.length * Integer.BYTES);
        }
        @Override public void close() { JCudaDriver.cuMemFree(pointer); }
    }
}
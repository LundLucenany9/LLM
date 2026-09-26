package de.lundlucenany9.llm;

import jcuda.Pointer;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.JCudaDriver;

final class CudaIntBuffer implements AutoCloseable {
    private final CUdeviceptr pointer = new CUdeviceptr();
    private final int length;
    private boolean closed;

    CudaIntBuffer(int length) {
        if (length <= 0) throw new IllegalArgumentException("Buffer length must be greater than zero");
        this.length = length;
        CudaContext.get();
        JCudaDriver.cuMemAlloc(pointer, (long) length * Integer.BYTES);
    }

    static CudaIntBuffer from(int[] values) {
        if (values == null || values.length == 0) throw new IllegalArgumentException("Values must not be empty");
        CudaIntBuffer buffer = new CudaIntBuffer(values.length);
        try {
            buffer.copyFrom(values);
            return buffer;
        } catch (RuntimeException | Error e) {
            buffer.close();
            throw e;
        }
    }

    void copyFrom(int[] values) {
        ensureOpen();
        if (values == null || values.length != length) throw new IllegalArgumentException("Array has incorrect length");
        JCudaDriver.cuMemcpyHtoD(pointer, Pointer.to(values), (long) length * Integer.BYTES);
    }

    int[] toArray() {
        ensureOpen();
        int[] values = new int[length];
        JCudaDriver.cuMemcpyDtoH(Pointer.to(values), pointer, (long) length * Integer.BYTES);
        return values;
    }

    void copyFromAt(int index, int value) {
        ensureOpen();
        if (index < 0 || index >= length) {
            throw new IllegalArgumentException("Index outside buffer");
        }
        int[] singleValue = {value};
        JCudaDriver.cuMemcpyHtoD(
                pointer.withByteOffset((long) index * Integer.BYTES),
                Pointer.to(singleValue),
                Integer.BYTES
        );
    }

    CUdeviceptr pointer() {
        ensureOpen();
        return pointer;
    }

    CUdeviceptr pointerAt(int index) {
        ensureOpen();
        if (index < 0 || index >= length) throw new IllegalArgumentException("Index outside buffer");
        return pointer.withByteOffset((long) index * Integer.BYTES);
    }

    int length() {
        return length;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        JCudaDriver.cuMemFree(pointer);
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("CudaIntBuffer is already closed");
    }
}

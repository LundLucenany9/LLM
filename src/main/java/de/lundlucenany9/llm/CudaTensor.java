package de.lundlucenany9.llm;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicLong;

import jcuda.Pointer;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.JCudaDriver;

public final class CudaTensor implements AutoCloseable {

    private final int[] shape;
    private final int size;
    private static final AtomicLong ACTIVE_DEVICE_BYTES = new AtomicLong();

    private final CUdeviceptr deviceMemory;
    private boolean closed;

    public CudaTensor(Tensor tensor) {
        if (tensor == null) {
            throw new IllegalArgumentException("Tensor must not be null");
        }

        CudaContext.get();
        this.shape = tensor.shape();
        this.size = tensor.size();
        this.deviceMemory = new CUdeviceptr();

        JCudaDriver.cuMemAlloc(deviceMemory, (long) size * Float.BYTES);
        ACTIVE_DEVICE_BYTES.addAndGet((long) size * Float.BYTES);
        JCudaDriver.cuMemcpyHtoD(
                deviceMemory,
                Pointer.to(toArray(tensor)),
                (long) size * Float.BYTES
        );
    }

    private CudaTensor(int... shape) {
        CudaContext.get();
        this.shape = shape.clone();
        int calculatedSize = 1;
        for (int dimension : shape) {
            if (dimension <= 0) {
                throw new IllegalArgumentException("Dimensions must be greater than zero");
            }
            calculatedSize = Math.multiplyExact(calculatedSize, dimension);
        }
        this.size = calculatedSize;
        this.deviceMemory = new CUdeviceptr();
        JCudaDriver.cuMemAlloc(deviceMemory, (long) size * Float.BYTES);
        ACTIVE_DEVICE_BYTES.addAndGet((long) size * Float.BYTES);
    }

    private CudaTensor(int[] shape, CUdeviceptr source) {
        CudaContext.get();
        this.shape = shape.clone();
        this.size = Arrays.stream(shape).reduce(1, Math::multiplyExact);
        this.deviceMemory = new CUdeviceptr();
        JCudaDriver.cuMemAlloc(deviceMemory, (long) size * Float.BYTES);
        ACTIVE_DEVICE_BYTES.addAndGet((long) size * Float.BYTES);
        JCudaDriver.cuMemcpyDtoD(deviceMemory, source, (long) size * Float.BYTES);
    }

    static CudaTensor allocate(int... shape) {
        return new CudaTensor(shape);
    }

    static long activeDeviceBytes() {
        return ACTIVE_DEVICE_BYTES.get();
    }

    public int rank() { return shape.length; }
    public int size() { return size; }
    public int shape(int dimension) { return shape[dimension]; }
    public int[] shape() { return shape.clone(); }

    public boolean hasSameShape(CudaTensor other) {
        return other != null && Arrays.equals(shape, other.shape);
    }

    public Tensor toTensor() {
        ensureOpen();

        float[] values = new float[size];
        JCudaDriver.cuMemcpyDtoH(
                Pointer.to(values),
                deviceMemory,
                (long) size * Float.BYTES
        );

        Tensor tensor = new Tensor(shape);
        for (int i = 0; i < size; i++) {
            tensor.setFlat(values[i], i);
        }
        return tensor;
    }

    public Pointer devicePointer() {
        ensureOpen();
        return deviceMemory;
    }

    CUdeviceptr rawDevicePointer() {
        ensureOpen();
        return deviceMemory;
    }

    public CudaTensor add(CudaTensor other) { return binary(other, BinaryOperation.ADD); }
    public CudaTensor subtract(CudaTensor other) { return binary(other, BinaryOperation.SUBTRACT); }
    public CudaTensor multiply(CudaTensor other) { return binary(other, BinaryOperation.MULTIPLY); }

    public CudaTensor multiply(float scalar) {
        ensureOpen();
        CudaTensor result = copy();
        result.scaleInPlace(scalar);
        return result;
    }

    public void addInPlace(CudaTensor other) { binaryInPlace(other, BinaryOperation.ADD); }

    void copyFrom(CudaTensor other) {
        ensureOpen();
        if (other == null || !hasSameShape(other)) throw new IllegalArgumentException("Source tensor has incorrect shape");
        JCudaDriver.cuMemcpyDtoD(deviceMemory, other.deviceMemory, (long) size * Float.BYTES);
    }

    public void subtractInPlace(CudaTensor other) { binaryInPlace(other, BinaryOperation.SUBTRACT); }
    public void multiplyInPlace(CudaTensor other) { binaryInPlace(other, BinaryOperation.MULTIPLY); }

    public void scaleInPlace(float scalar) {
        ensureOpen();
        CudaKernels.scale(deviceMemory, size, scalar);
    }

    public CudaTensor sqrt() { return unary(UnaryOperation.SQRT); }
    public CudaTensor exp() { return unary(UnaryOperation.EXP); }
    public CudaTensor log() { return unary(UnaryOperation.LOG); }

    public CudaTensor transpose() {
        ensureOpen();
        if (rank() != 2) {
            throw new IllegalArgumentException("transpose requires a 2D tensor");
        }

        CudaTensor result = new CudaTensor(shape[1], shape[0]);
        CudaKernels.transpose(deviceMemory, result.deviceMemory, shape[0], shape[1]);
        return result;
    }

    public CudaTensor softmax() {
        ensureOpen();
        if (rank() != 2) {
            throw new IllegalArgumentException("Softmax is only supported for 2D tensors");
        }

        CudaTensor result = new CudaTensor(shape);
        CudaKernels.softmax(deviceMemory, result.deviceMemory, shape[0], shape[1]);
        return result;
    }

    public float sum() {
        ensureOpen();
        return CudaBlas.sum(this);
    }

    public float mean() {
        ensureOpen();
        return sum() / size;
    }

    public CudaTensor matmul(CudaTensor other) {
        ensureOpen();
        if (other == null) {
            throw new IllegalArgumentException("Other tensor must not be null");
        }
        other.ensureOpen();

        if (rank() != 2 || other.rank() != 2) {
            throw new IllegalArgumentException("matmul requires two 2D tensors");
        }
        if (shape[1] != other.shape[0]) {
            throw new IllegalArgumentException("Tensor dimensions do not match for matmul");
        }

        return CudaBlas.matmul(this, other);
    }

    private CudaTensor unary(UnaryOperation operation) {
        ensureOpen();
        CudaTensor result = copy();
        operation.apply(result);
        return result;
    }

    private CudaTensor binary(CudaTensor other, BinaryOperation operation) {
        ensureOpen();
        requireCompatible(other);
        CudaTensor result = copy();
        operation.applyInPlace(result, other);
        return result;
    }

    private void binaryInPlace(CudaTensor other, BinaryOperation operation) {
        ensureOpen();
        requireCompatible(other);
        operation.applyInPlace(this, other);
    }

    private void requireCompatible(CudaTensor other) {
        if (other == null) {
            throw new IllegalArgumentException("Other tensor must not be null");
        }
        other.ensureOpen();
        if (!Arrays.equals(shape, other.shape)) {
            throw new IllegalArgumentException("Tensor shapes must match");
        }
    }

    CudaTensor copy() {
        ensureOpen();
        return new CudaTensor(shape, deviceMemory);
    }

    @Override
    public void close() {
        if (!closed) {
            JCudaDriver.cuMemFree(deviceMemory);
            ACTIVE_DEVICE_BYTES.addAndGet(-(long) size * Float.BYTES);
            closed = true;
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("CudaTensor is already closed");
        }
    }

    private static float[] toArray(Tensor tensor) {
        float[] values = new float[tensor.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = tensor.getFlat(i);
        }
        return values;
    }

    private enum BinaryOperation {
        ADD {
            @Override void applyInPlace(CudaTensor a, CudaTensor b) {
                CudaKernels.add(a.deviceMemory, b.deviceMemory, a.size);
            }
        },
        SUBTRACT {
            @Override void applyInPlace(CudaTensor a, CudaTensor b) {
                CudaKernels.subtract(a.deviceMemory, b.deviceMemory, a.size);
            }
        },
        MULTIPLY {
            @Override void applyInPlace(CudaTensor a, CudaTensor b) {
                CudaKernels.multiply(a.deviceMemory, b.deviceMemory, a.size);
            }
        };

        abstract void applyInPlace(CudaTensor a, CudaTensor b);
    }

    private enum UnaryOperation {
        SQRT {
            @Override void apply(CudaTensor a) { CudaKernels.sqrt(a.deviceMemory, a.size); }
        },
        EXP {
            @Override void apply(CudaTensor a) { CudaKernels.exp(a.deviceMemory, a.size); }
        },
        LOG {
            @Override void apply(CudaTensor a) { CudaKernels.log(a.deviceMemory, a.size); }
        };

        abstract void apply(CudaTensor a);
    }
}

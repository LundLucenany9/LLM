package de.lundlucenany9.llm;

import jcuda.Pointer;
import jcuda.driver.JCudaDriver;
import jcuda.jcublas.JCublas2;
import jcuda.jcublas.cublasHandle;
import jcuda.jcublas.cublasOperation;

final class CudaBlas {

    private static cublasHandle handle;
    private static boolean initialized;

    private CudaBlas() {
    }

    static synchronized CudaTensor matmul(CudaTensor left, CudaTensor right) {
        if (left.rank() != 2 || right.rank() != 2) {
            throw new IllegalArgumentException("matmul requires two 2D tensors");
        }

        int rows = left.shape(0);
        int inner = left.shape(1);
        int columns = right.shape(1);

        if (inner != right.shape(0)) {
            throw new IllegalArgumentException("Tensor dimensions do not match for matmul");
        }

        ensureInitialized();

        CudaTensor result = CudaTensor.allocate(rows, columns);
        float[] alpha = {1.0f};
        float[] beta = {0.0f};

        // Tensor is row-major. cuBLAS is column-major, so C = A * B
        // is evaluated as C^T = B^T * A^T without copying either input.
        JCublas2.cublasSgemm(
                handle,
                cublasOperation.CUBLAS_OP_N,
                cublasOperation.CUBLAS_OP_N,
                columns,
                rows,
                inner,
                Pointer.to(alpha),
                right.rawDevicePointer(),
                columns,
                left.rawDevicePointer(),
                inner,
                Pointer.to(beta),
                result.rawDevicePointer(),
                columns
        );

        if (!CudaKernels.isAsynchronousExecution()) {
            JCudaDriver.cuCtxSynchronize();
        }
        return result;
    }

    static synchronized void matmulInto(CudaTensor left, CudaTensor right, CudaTensor result) {
        if (left.rank() != 2 || right.rank() != 2 || result.rank() != 2) {
            throw new IllegalArgumentException("matmul requires three 2D tensors");
        }
        int rows = left.shape(0);
        int inner = left.shape(1);
        int columns = right.shape(1);
        if (inner != right.shape(0) || result.shape(0) != rows || result.shape(1) != columns) {
            throw new IllegalArgumentException("Tensor dimensions do not match for matmul");
        }
        ensureInitialized();
        float[] alpha = {1.0f};
        float[] beta = {0.0f};
        JCublas2.cublasSgemm(
                handle,
                cublasOperation.CUBLAS_OP_N,
                cublasOperation.CUBLAS_OP_N,
                columns,
                rows,
                inner,
                Pointer.to(alpha),
                right.rawDevicePointer(),
                columns,
                left.rawDevicePointer(),
                inner,
                Pointer.to(beta),
                result.rawDevicePointer(),
                columns
        );
        if (!CudaKernels.isAsynchronousExecution()) {
            JCudaDriver.cuCtxSynchronize();
        }
    }

    static synchronized void matmulRightPrefixInto(CudaTensor left, CudaTensor right, int rightRows, CudaTensor result) {
        if (left.rank() != 2 || right.rank() != 2 || result.rank() != 2) {
            throw new IllegalArgumentException("matmul requires three 2D tensors");
        }
        int rows = left.shape(0);
        int inner = left.shape(1);
        if (right.shape(1) != inner) {
            throw new IllegalArgumentException("Tensor dimensions do not match for matmul");
        }
        if (rightRows <= 0 || rightRows > right.shape(0)) {
            throw new IllegalArgumentException("Invalid right prefix length");
        }
        if (result.shape(0) != rows || result.shape(1) < rightRows) {
            throw new IllegalArgumentException("Result tensor is too small for matmul");
        }

        ensureInitialized();
        float[] alpha = {1.0f};
        float[] beta = {0.0f};

        JCublas2.cublasSgemm(
                handle,
                cublasOperation.CUBLAS_OP_T,
                cublasOperation.CUBLAS_OP_N,
                rightRows,
                rows,
                inner,
                Pointer.to(alpha),
                right.rawDevicePointer(),
                inner,
                left.rawDevicePointer(),
                inner,
                Pointer.to(beta),
                result.rawDevicePointer(),
                result.shape(1)
        );
        if (!CudaKernels.isAsynchronousExecution()) {
            JCudaDriver.cuCtxSynchronize();
        }
    }

    static synchronized CudaTensor matmulRightPrefix(CudaTensor left, CudaTensor right, int rightRows) {
        if (left.rank() != 2 || right.rank() != 2) {
            throw new IllegalArgumentException("matmul requires two 2D tensors");
        }
        int rows = left.shape(0);
        int inner = left.shape(1);
        if (right.shape(1) != inner) {
            throw new IllegalArgumentException("Tensor dimensions do not match for matmul");
        }
        if (rightRows <= 0 || rightRows > right.shape(0)) {
            throw new IllegalArgumentException("Invalid right prefix length");
        }

        ensureInitialized();
        CudaTensor result = CudaTensor.allocate(rows, rightRows);
        float[] alpha = {1.0f};
        float[] beta = {0.0f};

        // right is row-major [rightRows, inner]. Its column-major view is
        // [inner, rightRows], so transpose it to obtain [rightRows, inner].
        // left is row-major [rows, inner], represented column-major as [inner, rows].
        JCublas2.cublasSgemm(
                handle,
                cublasOperation.CUBLAS_OP_T,
                cublasOperation.CUBLAS_OP_N,
                rightRows,
                rows,
                inner,
                Pointer.to(alpha),
                right.rawDevicePointer(),
                inner,
                left.rawDevicePointer(),
                inner,
                Pointer.to(beta),
                result.rawDevicePointer(),
                rightRows
        );
        if (!CudaKernels.isAsynchronousExecution()) {
            JCudaDriver.cuCtxSynchronize();
        }
        return result;
    }

    static synchronized void matmulLeftPrefixInto(
            CudaTensor left,
            int leftColumns,
            CudaTensor right,
            int rightRows,
            CudaTensor result
    ) {
        if (left.rank() != 2 || right.rank() != 2 || result.rank() != 2) {
            throw new IllegalArgumentException("matmul requires three 2D tensors");
        }
        int rows = left.shape(0);
        int inner = leftColumns;
        int columns = right.shape(1);
        if (leftColumns <= 0 || leftColumns > left.shape(1)
                || rightRows <= 0 || rightRows > right.shape(0)
                || inner != rightRows
                || result.shape(0) != rows || result.shape(1) != columns) {
            throw new IllegalArgumentException("Tensor dimensions do not match for matmul");
        }

        ensureInitialized();
        float[] alpha = {1.0f};
        float[] beta = {0.0f};
        JCublas2.cublasSgemm(
                handle,
                cublasOperation.CUBLAS_OP_N,
                cublasOperation.CUBLAS_OP_N,
                columns,
                rows,
                rightRows,
                Pointer.to(alpha),
                right.rawDevicePointer(),
                columns,
                left.rawDevicePointer(),
                left.shape(1),
                Pointer.to(beta),
                result.rawDevicePointer(),
                columns
        );
        if (!CudaKernels.isAsynchronousExecution()) {
            JCudaDriver.cuCtxSynchronize();
        }
    }

    static synchronized CudaTensor matmulLeftPrefix(CudaTensor left, CudaTensor right, int rightRows) {
        return matmulLeftPrefix(left, rightRows, right, rightRows);
    }

    static synchronized CudaTensor matmulLeftPrefix(CudaTensor left, int leftColumns, CudaTensor right, int rightRows) {
        if (left.rank() != 2 || right.rank() != 2) {
            throw new IllegalArgumentException("matmul requires two 2D tensors");
        }
        int rows = left.shape(0);
        int inner = leftColumns;
        if (leftColumns <= 0 || leftColumns > left.shape(1)
                || right.shape(1) <= 0 || rightRows <= 0 || rightRows > right.shape(0)) {
            throw new IllegalArgumentException("Invalid right prefix length");
        }
        if (inner != rightRows) {
            throw new IllegalArgumentException("Tensor dimensions do not match for matmul");
        }

        int columns = right.shape(1);
        ensureInitialized();
        CudaTensor result = CudaTensor.allocate(rows, columns);
        float[] alpha = {1.0f};
        float[] beta = {0.0f};

        // right prefix is row-major [rightRows, columns]. Its column-major
        // view is [columns, rightRows]. left is [rows, rightRows].
        JCublas2.cublasSgemm(
                handle,
                cublasOperation.CUBLAS_OP_N,
                cublasOperation.CUBLAS_OP_N,
                columns,
                rows,
                rightRows,
                Pointer.to(alpha),
                right.rawDevicePointer(),
                columns,
                left.rawDevicePointer(),
                left.shape(1),
                Pointer.to(beta),
                result.rawDevicePointer(),
                columns
        );
        if (!CudaKernels.isAsynchronousExecution()) {
            JCudaDriver.cuCtxSynchronize();
        }
        return result;
    }

    static synchronized float sum(CudaTensor tensor) {
        CudaTensor result = CudaTensor.allocate(1);
        try {
            CudaKernels.sumRows(
                    tensor.rawDevicePointer(),
                    result.rawDevicePointer(),
                    1,
                    tensor.size()
            );
            return result.toTensor().getFlat(0);
        } finally {
            result.close();
        }
    }

    private static void ensureInitialized() {
        if (initialized) {
            return;
        }

        CudaContext.get();
        JCublas2.setExceptionsEnabled(true);
        handle = new cublasHandle();
        JCublas2.cublasCreate(handle);
        initialized = true;
    }
}

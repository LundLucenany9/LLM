package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaTensorSoftmaxTest {

    @Test
    void computesSoftmaxIndependentlyForEachRow() {
        Tensor source = new Tensor(2, 3);
        float[] values = {1, 2, 3, 1, 1, 1};
        for (int i = 0; i < values.length; i++) {
            source.setFlat(values[i], i);
        }

        try (CudaTensor tensor = new CudaTensor(source);
             CudaTensor result = tensor.softmax()) {
            assertArrayEquals(new int[]{2, 3}, result.shape());
            assertArrayEquals(
                    new float[]{
                            0.09003057f, 0.24472848f, 0.66524094f,
                            1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f
                    },
                    values(result),
                    1e-5f
            );
        }
    }

    @Test
    void computesSoftmaxInPlace() {
        Tensor source = new Tensor(1, 3);
        source.setFlat(1.0f, 0);
        source.setFlat(2.0f, 1);
        source.setFlat(3.0f, 2);

        try (CudaTensor tensor = new CudaTensor(source)) {
            CudaKernels.softmaxInPlace(tensor.rawDevicePointer(), 1, 3);
            assertArrayEquals(
                    new float[]{0.09003057f, 0.24472848f, 0.66524094f},
                    values(tensor),
                    1e-5f
            );
        }
    }

    @Test
    void isNumericallyStableForLargeValues() {
        Tensor source = new Tensor(1, 3);
        source.setFlat(1000.0f, 0);
        source.setFlat(1001.0f, 1);
        source.setFlat(1002.0f, 2);

        try (CudaTensor tensor = new CudaTensor(source);
             CudaTensor result = tensor.softmax()) {
            assertArrayEquals(
                    new float[]{0.09003057f, 0.24472848f, 0.66524094f},
                    values(result),
                    1e-5f
            );
        }
    }

    @Test
    void rejectsNonTwoDimensionalTensor() {
        try (CudaTensor tensor = new CudaTensor(new Tensor(3))) {
            assertThrows(IllegalArgumentException.class, tensor::softmax);
        }
    }

    private static float[] values(CudaTensor tensor) {
        Tensor cpu = tensor.toTensor();
        float[] values = new float[cpu.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = cpu.getFlat(i);
        }
        return values;
    }
}

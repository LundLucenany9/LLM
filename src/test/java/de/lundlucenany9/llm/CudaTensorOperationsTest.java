package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaTensorOperationsTest {

    @Test
    void supportsElementwiseOperations() {
        Tensor a = tensor(1, -2, 4, 9);
        Tensor b = tensor(2, 3, -1, 3);

        try (CudaTensor gpuA = new CudaTensor(a); CudaTensor gpuB = new CudaTensor(b)) {
            assertArrayEquals(new float[]{3, 1, 3, 12}, values(gpuA.add(gpuB)), 1e-6f);
            assertArrayEquals(new float[]{-1, -5, 5, 6}, values(gpuA.subtract(gpuB)), 1e-6f);
            assertArrayEquals(new float[]{2, -6, -4, 27}, values(gpuA.multiply(gpuB)), 1e-6f);
        }
    }

    @Test
    void supportsInPlaceElementwiseOperations() {
        try (CudaTensor a = new CudaTensor(tensor(1, 2, 3, 4));
             CudaTensor b = new CudaTensor(tensor(5, 6, 7, 8))) {
            a.addInPlace(b);
            assertArrayEquals(new float[]{6, 8, 10, 12}, values(a), 1e-6f);

            a.subtractInPlace(b);
            assertArrayEquals(new float[]{1, 2, 3, 4}, values(a), 1e-6f);

            a.multiplyInPlace(b);
            assertArrayEquals(new float[]{5, 12, 21, 32}, values(a), 1e-6f);
        }
    }

    @Test
    void scalarMultiplyReturnsIndependentTensor() {
        try (CudaTensor source = new CudaTensor(tensor(1, 2, 3, 4));
             CudaTensor result = source.multiply(2.5f)) {
            assertArrayEquals(new float[]{2.5f, 5, 7.5f, 10}, values(result), 1e-6f);
            assertArrayEquals(new float[]{1, 2, 3, 4}, values(source), 1e-6f);
        }
    }

    @Test
    void rejectsDifferentShapesForElementwiseOperations() {
        try (CudaTensor a = new CudaTensor(new Tensor(2, 3));
             CudaTensor b = new CudaTensor(new Tensor(3, 2))) {
            assertThrows(IllegalArgumentException.class, () -> a.add(b));
            assertThrows(IllegalArgumentException.class, () -> a.subtract(b));
            assertThrows(IllegalArgumentException.class, () -> a.multiply(b));
        }
    }

    private static Tensor tensor(float... values) {
        Tensor tensor = new Tensor(2, 2);
        for (int i = 0; i < values.length; i++) {
            tensor.setFlat(values[i], i);
        }
        return tensor;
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

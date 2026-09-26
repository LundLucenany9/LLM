package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaTensorMathTest {

    @Test
    void supportsExpSqrtAndLog() {
        try (CudaTensor tensor = new CudaTensor(tensor(1, 4, 9, 16))) {
            try (CudaTensor sqrt = tensor.sqrt()) {
                assertArrayEquals(new float[]{1, 2, 3, 4}, values(sqrt), 1e-5f);
            }

            try (CudaTensor exp = tensor.exp()) {
                float[] expected = {
                        (float) Math.exp(1),
                        (float) Math.exp(4),
                        (float) Math.exp(9),
                        (float) Math.exp(16)
                };
                float[] actual = values(exp);
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(expected[i], actual[i], Math.max(1e-5f, Math.abs(expected[i]) * 1e-6f));
                }
            }
        }

        try (CudaTensor tensor = new CudaTensor(tensor(1, 2, 4, 8))) {
            try (CudaTensor log = tensor.log()) {
                assertArrayEquals(new float[]{0, (float) Math.log(2), (float) Math.log(4), (float) Math.log(8)},
                        values(log), 1e-5f);
            }
        }
    }

    @Test
    void supportsSumAndMean() {
        try (CudaTensor tensor = new CudaTensor(tensor(1, 2, 3, 4, 5))) {
            assertEquals(15.0f, tensor.sum(), 1e-5f);
            assertEquals(3.0f, tensor.mean(), 1e-5f);
        }
    }

    @Test
    void supportsMatrixMultiplication() {
        Tensor left = new Tensor(2, 3);
        Tensor right = new Tensor(3, 2);

        float[] leftValues = {1, 2, 3, 4, 5, 6};
        float[] rightValues = {7, 8, 9, 10, 11, 12};
        for (int i = 0; i < leftValues.length; i++) {
            left.setFlat(leftValues[i], i);
            right.setFlat(rightValues[i], i);
        }

        try (CudaTensor gpuLeft = new CudaTensor(left);
             CudaTensor gpuRight = new CudaTensor(right);
             CudaTensor result = gpuLeft.matmul(gpuRight)) {
            assertArrayEquals(new int[]{2, 2}, result.shape());
            assertArrayEquals(new float[]{58, 64, 139, 154}, values(result), 1e-4f);
        }
    }

    @Test
    void rejectsInvalidMatrixMultiplicationShapes() {
        try (CudaTensor left = new CudaTensor(new Tensor(2, 3));
             CudaTensor right = new CudaTensor(new Tensor(2, 2))) {
            assertThrows(IllegalArgumentException.class, () -> left.matmul(right));
        }

        try (CudaTensor vector = new CudaTensor(new Tensor(3));
             CudaTensor matrix = new CudaTensor(new Tensor(3, 2))) {
            assertThrows(IllegalArgumentException.class, () -> vector.matmul(matrix));
        }
    }

    private static Tensor tensor(float... values) {
        Tensor tensor = new Tensor(values.length);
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

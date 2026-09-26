package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaLinearBackwardTest {

    @Test
    void computesInputWeightAndBiasGradientsOnGpu() {
        Linear linear = new Linear(3, 2);
        linear.setWeights(matrix(3, 2, 1, 2, 3, 4, 5, 6));
        linear.setBias(vector(10, 20));

        try (CudaLinear cudaLinear = new CudaLinear(linear);
             CudaTensor input = new CudaTensor(matrix(2, 3, 1, 2, 3, 4, 5, 6));
             CudaTensor outputGradient = new CudaTensor(matrix(2, 2, 1, 2, 3, 4))) {

            try (CudaTensor inputGradient = cudaLinear.backward(input, outputGradient)) {
                assertArrayEquals(new float[]{5, 11, 17, 11, 25, 39}, values(inputGradient), 1e-5f);
                assertArrayEquals(new float[]{13, 18, 17, 24, 21, 30},
                        values(cudaLinear.getWeightGradient()), 1e-5f);
                assertArrayEquals(new float[]{4, 6},
                        values(cudaLinear.getBiasGradient()), 1e-5f);
            }
        }
    }

    @Test
    void rejectsWrongGradientShape() {
        Linear linear = new Linear(3, 2);
        try (CudaLinear cudaLinear = new CudaLinear(linear);
             CudaTensor input = new CudaTensor(new Tensor(2, 3));
             CudaTensor gradient = new CudaTensor(new Tensor(2, 3))) {
            assertThrows(IllegalArgumentException.class, () -> cudaLinear.backward(input, gradient));
        }
    }

    private static Tensor matrix(int rows, int columns, float... values) {
        Tensor tensor = new Tensor(rows, columns);
        for (int i = 0; i < values.length; i++) {
            tensor.setFlat(values[i], i);
        }
        return tensor;
    }

    private static Tensor vector(float... values) {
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

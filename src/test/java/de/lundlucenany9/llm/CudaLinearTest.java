package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaLinearTest {

    @Test
    void computesMatrixMultiplicationAndBiasOnGpu() {
        Linear linear = new Linear(3, 2);
        linear.setWeights(weightMatrix(1, 2, 3, 4, 5, 6));
        linear.setBias(vector(10, 20));

        try (CudaLinear cudaLinear = new CudaLinear(linear);
             CudaTensor input = new CudaTensor(inputMatrix(1, 2, 3, 4, 5, 6))) {
            try (CudaTensor output = cudaLinear.forward(input)) {
                assertArrayEquals(new int[]{2, 2}, output.shape());
                assertArrayEquals(new float[]{32, 48, 59, 84}, values(output), 1e-5f);
            }
        }
    }

    @Test
    void rejectsWrongInputShape() {
        Linear linear = new Linear(3, 2);
        try (CudaLinear cudaLinear = new CudaLinear(linear);
             CudaTensor input = new CudaTensor(new Tensor(2, 4))) {
            assertThrows(IllegalArgumentException.class, () -> cudaLinear.forward(input));
        }
    }

    private static Tensor weightMatrix(float... values) {
        Tensor tensor = new Tensor(3, 2);
        for (int i = 0; i < values.length; i++) tensor.setFlat(values[i], i);
        return tensor;
    }

    private static Tensor inputMatrix(float... values) {
        Tensor tensor = new Tensor(2, 3);
        for (int i = 0; i < values.length; i++) tensor.setFlat(values[i], i);
        return tensor;
    }

    private static Tensor vector(float... values) {
        Tensor tensor = new Tensor(values.length);
        for (int i = 0; i < values.length; i++) tensor.setFlat(values[i], i);
        return tensor;
    }

    private static float[] values(CudaTensor tensor) {
        Tensor cpu = tensor.toTensor();
        float[] values = new float[cpu.size()];
        for (int i = 0; i < values.length; i++) values[i] = cpu.getFlat(i);
        return values;
    }
}

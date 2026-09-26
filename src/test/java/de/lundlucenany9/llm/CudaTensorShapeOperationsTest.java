package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaTensorShapeOperationsTest {

    @Test
    void transposesTwoDimensionalTensor() {
        Tensor source = new Tensor(2, 3);
        float[] values = {1, 2, 3, 4, 5, 6};
        for (int i = 0; i < values.length; i++) {
            source.setFlat(values[i], i);
        }

        try (CudaTensor tensor = new CudaTensor(source);
             CudaTensor transposed = tensor.transpose()) {
            assertArrayEquals(new int[]{3, 2}, transposed.shape());
            assertArrayEquals(new float[]{1, 4, 2, 5, 3, 6}, values(transposed), 1e-6f);
        }
    }

    @Test
    void rejectsTransposeOfNonMatrix() {
        try (CudaTensor tensor = new CudaTensor(new Tensor(6))) {
            assertThrows(IllegalArgumentException.class, tensor::transpose);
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

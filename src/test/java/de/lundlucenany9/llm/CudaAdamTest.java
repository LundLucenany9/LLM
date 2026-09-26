package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaAdamTest {
    @Test
    void matchesCpuAdam() {
        Tensor cpuParameter = matrix(1, 2, 1, 2);
        Tensor gradient = matrix(1, 2, 0.5f, -1f);

        Adam cpuAdam = new Adam(0.01f);
        cpuAdam.step(new Tensor[]{cpuParameter}, new Tensor[]{gradient});

        Tensor gpuParameterSource = matrix(1, 2, 1, 2);

        try (CudaTensor gpuParameter = new CudaTensor(gpuParameterSource);
             CudaTensor gpuGradient = new CudaTensor(gradient)) {
            CudaAdam gpuAdam = new CudaAdam(0.01f);
            gpuAdam.step(
                    new CudaTensor[]{gpuParameter},
                    new CudaTensor[]{gpuGradient}
            );

            assertArrayEquals(flat(cpuParameter), flat(gpuParameter), 1e-5f);
        }
    }

    @Test
    void matchesCpuAdamAcrossMultipleStepsAndParameters() {
        Tensor cpuP1 = matrix(1, 2, 1f, -2f);
        Tensor cpuP2 = matrix(2, 1, 3f, 4f);
        Tensor cpuG1 = matrix(1, 2, 0.5f, -1f);
        Tensor cpuG2 = matrix(2, 1, -0.25f, 0.75f);
        Adam cpu = new Adam(0.003f, 0.8f, 0.97f, 1e-6f);

        try (CudaTensor p1 = new CudaTensor(cpuP1);
             CudaTensor p2 = new CudaTensor(cpuP2);
             CudaTensor g1 = new CudaTensor(cpuG1);
             CudaTensor g2 = new CudaTensor(cpuG2)) {
            CudaAdam gpu = new CudaAdam(0.003f, 0.8f, 0.97f, 1e-6f);

            for (int step = 0; step < 3; step++) {
                cpu.step(new Tensor[]{cpuP1, cpuP2}, new Tensor[]{cpuG1, cpuG2});
                gpu.step(new CudaTensor[]{p1, p2}, new CudaTensor[]{g1, g2});
                assertArrayEquals(flat(cpuP1), flat(p1), 1e-5f);
                assertArrayEquals(flat(cpuP2), flat(p2), 1e-5f);
            }
        }
    }

    @Test
    void canBeClosedAfterUse() {
        CudaAdam adam = new CudaAdam(0.01f);
        try (CudaTensor parameter = new CudaTensor(matrix(1, 2, 1f, 2f));
             CudaTensor gradient = new CudaTensor(matrix(1, 2, 0.5f, -1f))) {
            adam.step(new CudaTensor[]{parameter}, new CudaTensor[]{gradient});
            adam.close();
            adam.close();
            assertThrows(IllegalStateException.class,
                    () -> adam.step(new CudaTensor[]{parameter}, new CudaTensor[]{gradient}));
        }
    }

    @Test
    void rejectsChangingParameterShape() {
        try (CudaTensor parameter = new CudaTensor(matrix(1, 2, 1f, 2f));
             CudaTensor gradient = new CudaTensor(matrix(1, 2, 1f, 2f));
             CudaTensor changed = new CudaTensor(matrix(1, 3, 1f, 2f, 3f));
             CudaTensor changedGradient = new CudaTensor(matrix(1, 3, 1f, 2f, 3f))) {
            CudaAdam adam = new CudaAdam(0.01f);
            adam.step(new CudaTensor[]{parameter}, new CudaTensor[]{gradient});
            org.junit.jupiter.api.Assertions.assertThrows(
                    IllegalArgumentException.class,
                    () -> adam.step(new CudaTensor[]{changed}, new CudaTensor[]{changedGradient})
            );
        }
    }

    private static Tensor matrix(int rows, int columns, float... values) {
        Tensor tensor = new Tensor(rows, columns);
        for (int i = 0; i < values.length; i++) {
            tensor.setFlat(values[i], i);
        }
        return tensor;
    }

    private static float[] flat(Tensor tensor) {
        float[] values = new float[tensor.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = tensor.getFlat(i);
        }
        return values;
    }

    private static float[] flat(CudaTensor tensor) {
        return flat(tensor.toTensor());
    }
}
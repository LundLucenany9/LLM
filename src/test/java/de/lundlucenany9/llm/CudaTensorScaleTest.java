package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class CudaTensorScaleTest {

    @Test
    void scalesTensorInPlaceOnGpu() {
        Tensor source = new Tensor(4);
        float[] values = {1.0f, -2.0f, 3.5f, 4.0f};

        for (int i = 0; i < values.length; i++) {
            source.setFlat(values[i], i);
        }

        try (CudaTensor gpuTensor = new CudaTensor(source)) {
            gpuTensor.scaleInPlace(2.5f);

            assertArrayEquals(
                    new float[]{2.5f, -5.0f, 8.75f, 10.0f},
                    toArray(gpuTensor.toTensor()),
                    1e-6f
            );
        }
    }

    private static float[] toArray(Tensor tensor) {
        float[] values = new float[tensor.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = tensor.getFlat(i);
        }
        return values;
    }
}

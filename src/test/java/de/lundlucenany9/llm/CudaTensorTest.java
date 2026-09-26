package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaTensorTest {

    @Test
    void roundTripsTensorThroughGpuMemory() {
        Tensor source = new Tensor(2, 3);
        float[] values = {1.0f, -2.5f, 3.0f, 4.5f, 0.0f, 7.25f};

        for (int i = 0; i < values.length; i++) {
            source.setFlat(values[i], i);
        }

        try (CudaTensor gpuTensor = new CudaTensor(source)) {
            assertArrayEquals(new int[]{2, 3}, gpuTensor.shape());
            assertArrayEquals(values, toArray(gpuTensor.toTensor()));
        }
    }

    @Test
    void rejectsAccessAfterClose() {
        Tensor source = new Tensor(3);
        CudaTensor gpuTensor = new CudaTensor(source);

        gpuTensor.close();

        assertThrows(IllegalStateException.class, gpuTensor::toTensor);
        assertThrows(IllegalStateException.class, gpuTensor::devicePointer);
    }

    private static float[] toArray(Tensor tensor) {
        float[] values = new float[tensor.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = tensor.getFlat(i);
        }
        return values;
    }
}

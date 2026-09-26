package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CudaKernelsArgmaxTest {

    @Test
    void argmaxFindsLargestValue() {
        Tensor input = new Tensor(1, 4);
        input.setFlat(1.0f, 0);
        input.setFlat(9.0f, 1);
        input.setFlat(3.0f, 2);
        input.setFlat(4.0f, 3);

        try (CudaTensor cudaInput = new CudaTensor(input)) {
            assertEquals(1, CudaKernels.argmax(cudaInput.rawDevicePointer(), 1, 4));
        }
    }

    @Test
    void argmaxKeepsFirstIndexOnTie() {
        Tensor input = new Tensor(1, 4);
        input.setFlat(5.0f, 0);
        input.setFlat(5.0f, 1);
        input.setFlat(3.0f, 2);
        input.setFlat(1.0f, 3);

        try (CudaTensor cudaInput = new CudaTensor(input)) {
            assertEquals(0, CudaKernels.argmax(cudaInput.rawDevicePointer(), 1, 4));
        }
    }
}

package de.lundlucenany9.llm;

import jcuda.Pointer;
import jcuda.runtime.JCuda;
import jcuda.runtime.cudaDeviceProp;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class JCudaMinimalTest {

    @Test
    void cudaCanAllocateCopyAndFreeDeviceMemory() {
        int[] deviceCount = {0};
        JCuda.cudaGetDeviceCount(deviceCount);
        assertTrue(deviceCount[0] >= 1, "Expected at least one CUDA device");

        cudaDeviceProp properties = new cudaDeviceProp();
        JCuda.cudaGetDeviceProperties(properties, 0);
        assertNotNull(properties.name);

        System.out.println("CUDA device: " + properties.name);
        System.out.println("Compute capability: " + properties.major + "." + properties.minor);

        float[] hostInput = {1.0f, 2.0f, 3.0f, 4.0f};
        float[] hostOutput = new float[hostInput.length];
        Pointer deviceMemory = new Pointer();

        try {
            JCuda.cudaMalloc(deviceMemory, (long) hostInput.length * Float.BYTES);
            JCuda.cudaMemcpy(
                    deviceMemory,
                    Pointer.to(hostInput),
                    (long) hostInput.length * Float.BYTES,
                    jcuda.runtime.cudaMemcpyKind.cudaMemcpyHostToDevice
            );
            JCuda.cudaMemcpy(
                    Pointer.to(hostOutput),
                    deviceMemory,
                    (long) hostOutput.length * Float.BYTES,
                    jcuda.runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost
            );
        } finally {
            JCuda.cudaFree(deviceMemory);
        }

        for (int i = 0; i < hostInput.length; i++) {
            assertEquals(hostInput[i], hostOutput[i]);
        }
    }
}

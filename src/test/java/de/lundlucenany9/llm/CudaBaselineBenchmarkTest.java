package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class CudaBaselineBenchmarkTest {

    @Test
    void recordsCurrentCudaBaseline() {
        int vocabularySize = 256;
        int embeddingSize = 32;
        int numHeads = 4;
        int hiddenSize = 64;
        int numLayers = 2;
        int maxSequenceLength = 32;
        int[] input = {1, 7, 12, 19, 23, 31, 42, 55};
        int generationTokens = 8;

        LanguageModel cpuModel = new LanguageModel(
                vocabularySize,
                embeddingSize,
                numHeads,
                hiddenSize,
                numLayers,
                maxSequenceLength
        );

        long baselineBytes = CudaTensor.activeDeviceBytes();

        try (CudaLanguageModel gpuModel = new CudaLanguageModel(cpuModel)) {
            long modelBytes = CudaTensor.activeDeviceBytes();
            long parameterCount = 0;
            for (CudaTensor parameter : gpuModel.getParameters()) {
                parameterCount += parameter.size();
            }

            assertTrue(modelBytes > baselineBytes);
            assertTrue(parameterCount > 0);

            // Warm up CUDA/JIT/runtime effects before measuring.
            for (int i = 0; i < 3; i++) {
                try (CudaTensor ignored = gpuModel.forward(input)) {
                    // warm-up
                }
            }
            long persistentBytes = CudaTensor.activeDeviceBytes();

            int iterations = 20;
            long forwardStart = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                try (CudaTensor ignored = gpuModel.forward(input)) {
                    // measured forward pass
                }
            }
            long forwardNanos = System.nanoTime() - forwardStart;

            Tokenizer tokenizer = new Tokenizer() {
                @Override
                public int[] encode(String text) {
                    return new int[]{1, 7, 12, 19};
                }

                @Override
                public String decode(int[] ids) {
                    return java.util.Arrays.toString(ids);
                }

                @Override
                public int vocabularySize() {
                    return vocabularySize;
                }
            };

            CudaGenerator generator = new CudaGenerator(gpuModel, tokenizer);

            for (int i = 0; i < 3; i++) {
                generator.generate("baseline", generationTokens);
            }

            long generationStart = System.nanoTime();
            String generated = null;
            for (int i = 0; i < iterations; i++) {
                generated = generator.generate("baseline", generationTokens);
            }
            long generationNanos = System.nanoTime() - generationStart;

            assertNotNull(generated);

            long afterWorkloadBytes = CudaTensor.activeDeviceBytes();
            System.out.printf(
                    "[CUDA-BASELINE] device memory before workload=%d after workload=%d%n",
                    persistentBytes,
                    afterWorkloadBytes
            );
            assertTrue(
                    afterWorkloadBytes >= persistentBytes,
                    "CUDA device memory unexpectedly decreased below the model baseline"
            );

            System.out.printf(
                    "[CUDA-BASELINE] model=%d vocab=%d embed=%d heads=%d hidden=%d layers=%d context=%d%n",
                    parameterCount,
                    vocabularySize,
                    embeddingSize,
                    numHeads,
                    hiddenSize,
                    numLayers,
                    maxSequenceLength
            );
            System.out.printf(
                    "[CUDA-BASELINE] persistent device memory = %d bytes (%.2f MiB)%n",
                    persistentBytes,
                    persistentBytes / 1048576.0
            );
            System.out.printf(
                    "[CUDA-BASELINE] forward: %d iterations, %.3f ms/pass, %.2f passes/s%n",
                    iterations,
                    forwardNanos / 1_000_000.0 / iterations,
                    iterations * 1_000_000_000.0 / forwardNanos
            );
            System.out.printf(
                    "[CUDA-BASELINE] generation: %d iterations, %d new tokens, %.3f ms/pass, %.2f passes/s%n",
                    iterations,
                    generationTokens,
                    generationNanos / 1_000_000.0 / iterations,
                    iterations * 1_000_000_000.0 / generationNanos
            );

            long beforeClose = CudaTensor.activeDeviceBytes();
            System.out.printf(
                    "[CUDA-BASELINE] device memory immediately before model close = %d bytes%n",
                    beforeClose
            );
        }

        long afterClose = CudaTensor.activeDeviceBytes();
        assertEquals(
                baselineBytes,
                afterClose,
                "Baseline benchmark left CUDA device memory allocated"
        );
    }
}

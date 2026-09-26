package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.util.Locale;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CudaGenerationProfileTest {

    @Test
    void profilesFullGenerationPath() {
        int vocabularySize = 256;
        int embeddingSize = 32;
        int numHeads = 4;
        int hiddenSize = 64;
        int numLayers = 2;
        int maxSequenceLength = 32;

        LanguageModel cpuModel = new LanguageModel(
                vocabularySize,
                embeddingSize,
                numHeads,
                hiddenSize,
                numLayers,
                maxSequenceLength
        );

        long baselineBytes = CudaTensor.activeDeviceBytes();

        try (CudaLanguageModel gpuModel = new CudaLanguageModel(cpuModel);
             CudaIntBuffer token = CudaIntBuffer.from(new int[]{7})) {

            gpuModel.startGenerationCache();

            for (int i = 0; i < 5; i++) {
                gpuModel.profileGenerationToken(token.pointer(), 7);
            }

            int repetitions = 30;
            long[] totals = new long[3 + numLayers * 6];

            for (int i = 0; i < repetitions; i++) {
                long[] timings = gpuModel.profileGenerationToken(token.pointer(), 7);
                assertEquals(totals.length, timings.length);
                for (int j = 0; j < timings.length; j++) {
                    totals[j] += timings[j];
                }
            }

            String[] labels = new String[totals.length];
            labels[0] = "embedding";
            labels[1] = "positional";

            int index = 2;
            String[] blockStages = {
                    "attention_norm",
                    "attention",
                    "residual_1",
                    "ffn_norm",
                    "feed_forward",
                    "residual_2"
            };

            for (int block = 0; block < numLayers; block++) {
                for (String stage : blockStages) {
                    labels[index++] = "block_" + block + "_" + stage;
                }
            }
            labels[index] = "lm_head";

            long total = 0;
            for (long nanos : totals) total += nanos;

            System.out.println("[CUDA-PROFILE] full generation stage breakdown");
            System.out.printf(Locale.ROOT,
                    "[CUDA-PROFILE] repetitions=%d position=7%n",
                    repetitions);

            for (int i = 0; i < totals.length; i++) {
                double millis = totals[i] / 1_000_000.0 / repetitions;
                double percent = total == 0 ? 0.0 : totals[i] * 100.0 / total;
                System.out.printf(Locale.ROOT,
                        "[CUDA-PROFILE] %-28s %8.4f ms/pass %6.2f%%%n",
                        labels[i], millis, percent);
            }

            System.out.printf(Locale.ROOT,
                    "[CUDA-PROFILE] total serialized stage time %8.4f ms/pass%n",
                    total / 1_000_000.0 / repetitions);

            gpuModel.clearGenerationCache();
        }

        assertEquals(
                baselineBytes,
                CudaTensor.activeDeviceBytes(),
                "Generation profiler left CUDA device memory allocated"
        );
    }
}

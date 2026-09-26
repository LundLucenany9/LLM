package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class CudaGeneratorTest {
    @Test
    void generationIsStableAndReleasesDeviceMemory() {
        LanguageModel model = new LanguageModel(8, 4, 2, 6, 1, 8);
        Tokenizer tokenizer = new Tokenizer() {
            public int[] encode(String text) { return new int[]{0, 1}; }
            public String decode(int[] ids) { return java.util.Arrays.toString(ids); }
            public int vocabularySize() { return 8; }
        };

        long baseline = CudaTensor.activeDeviceBytes();

        try (CudaLanguageModel gpu = new CudaLanguageModel(model)) {
            long afterModelCreation = CudaTensor.activeDeviceBytes();
            assertTrue(afterModelCreation > baseline);

            CudaGenerator generator = new CudaGenerator(gpu, tokenizer);
            String first = generator.generate("ab", 2);
            long afterFirst = CudaTensor.activeDeviceBytes();

            String second = generator.generate("ab", 2);
            long afterSecond = CudaTensor.activeDeviceBytes();

            assertEquals(first, second, "Workspace reuse changed generation output");
            assertEquals(afterFirst, afterSecond, "Repeated generation leaked CUDA device memory");
        }

        assertEquals(
                baseline,
                CudaTensor.activeDeviceBytes(),
                "Model close did not release all CUDA device memory"
        );
    }

    @Test
    void samplingGenerationIsReproducibleAndReleasesMemory() {
        LanguageModel model = new LanguageModel(8, 4, 2, 6, 1, 8);
        Tokenizer tokenizer = new Tokenizer() {
            public int[] encode(String text) { return new int[]{0, 1}; }
            public String decode(int[] ids) { return java.util.Arrays.toString(ids); }
            public int vocabularySize() { return 8; }
        };

        long baseline = CudaTensor.activeDeviceBytes();

        try (CudaLanguageModel gpu = new CudaLanguageModel(model)) {
            CudaGenerator generator = new CudaGenerator(gpu, tokenizer);
            SamplingConfig config = new SamplingConfig(0.8f, 4, 0.95f, 42L);

            String first = generator.generate("ab", 4, config);
            long afterFirst = CudaTensor.activeDeviceBytes();

            String second = generator.generate("ab", 4, config);
            long afterSecond = CudaTensor.activeDeviceBytes();

            assertEquals(first, second, "Fixed sampling seed must reproduce generation");
            assertEquals(afterFirst, afterSecond, "Sampling generation leaked CUDA device memory");
        }

        assertEquals(baseline, CudaTensor.activeDeviceBytes());
    }

    @Test
    void matchesCpuGeneratorWithoutNewTokens() {
        LanguageModel model = new LanguageModel(8, 4, 2, 6, 1, 8);
        Tokenizer tokenizer = new CharacterTokenizer();
        String prompt = "ab";

        try (CudaLanguageModel gpu = new CudaLanguageModel(model)) {
            assertEquals(
                    new Generator(model, tokenizer).generate(prompt, 0),
                    new CudaGenerator(gpu, tokenizer).generate(prompt, 0)
            );
        }
    }
}

package de.lundlucenany9.llm;

public record SamplingConfig(
        float temperature,
        int topK,
        float topP,
        long seed
) {
    public SamplingConfig {
        if (!Float.isFinite(temperature) || temperature <= 0.0f) {
            throw new IllegalArgumentException("temperature must be finite and > 0");
        }
        if (topK < 0) {
            throw new IllegalArgumentException("topK must be >= 0");
        }
        if (!Float.isFinite(topP) || topP <= 0.0f || topP > 1.0f) {
            throw new IllegalArgumentException("topP must be in (0, 1]");
        }
    }

    public static SamplingConfig greedy() {
        return new SamplingConfig(1.0f, 1, 1.0f, 0L);
    }

    public static SamplingConfig defaultSampling(long seed) {
        return new SamplingConfig(0.8f, 40, 0.95f, seed);
    }
}

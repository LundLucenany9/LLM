package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.util.HashSet;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class CudaSamplingTest {
    @Test
    void topKOneIsGreedy() {
        float[] logits = {1.0f, 5.0f, 3.0f};

        SamplingConfig config = new SamplingConfig(2.0f, 1, 1.0f, 123L);

        for (int i = 0; i < 20; i++) {
            assertEquals(1, CudaSampling.sample(logits, config, new Random(i)));
        }
    }

    @Test
    void topKRestrictsCandidates() {
        float[] logits = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
        SamplingConfig config = new SamplingConfig(1.0f, 2, 1.0f, 123L);

        Set<Integer> samples = new HashSet<>();
        Random random = new Random(123L);

        for (int i = 0; i < 500; i++) {
            samples.add(CudaSampling.sample(logits, config, random));
        }

        assertTrue(samples.contains(0));
        assertTrue(samples.contains(1));
        assertTrue(samples.stream().allMatch(token -> token < 2));
    }

    @Test
    void topPRestrictsCandidates() {
        float[] logits = {5.0f, 4.0f, 0.0f, -1.0f, -2.0f};
        SamplingConfig config = new SamplingConfig(1.0f, 0, 0.8f, 123L);

        Set<Integer> samples = new HashSet<>();
        Random random = new Random(123L);

        for (int i = 0; i < 500; i++) {
            samples.add(CudaSampling.sample(logits, config, random));
        }

        assertTrue(samples.stream().allMatch(token -> token == 0 || token == 1));
    }

    @Test
    void sameSeedProducesSameSequence() {
        float[] logits = {2.0f, 1.5f, 1.0f, 0.5f};
        SamplingConfig config = new SamplingConfig(0.8f, 3, 0.95f, 42L);

        Random firstRandom = new Random(config.seed());
        Random secondRandom = new Random(config.seed());

        for (int i = 0; i < 100; i++) {
            assertEquals(
                    CudaSampling.sample(logits, config, firstRandom),
                    CudaSampling.sample(logits, config, secondRandom)
            );
        }
    }

    @Test
    void validatesConfiguration() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new SamplingConfig(0.0f, 0, 1.0f, 0L)
        );
        assertThrows(
                IllegalArgumentException.class,
                () -> new SamplingConfig(1.0f, -1, 1.0f, 0L)
        );
        assertThrows(
                IllegalArgumentException.class,
                () -> new SamplingConfig(1.0f, 0, 0.0f, 0L)
        );
        assertThrows(
                IllegalArgumentException.class,
                () -> new SamplingConfig(1.0f, 0, 1.1f, 0L)
        );
    }
}

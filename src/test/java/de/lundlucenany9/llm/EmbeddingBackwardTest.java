package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class EmbeddingBackwardTest {

    @Test
    void backwardAccumulatesGradientsForRepeatedTokens() {
        Embedding embedding = new Embedding(5, 3);

        int[] tokenIds = {2, 1, 2};
        Tensor outputGradient = new Tensor(3, 3);

        outputGradient.set(1.0f, 0, 0);
        outputGradient.set(2.0f, 0, 1);
        outputGradient.set(3.0f, 0, 2);

        outputGradient.set(4.0f, 1, 0);
        outputGradient.set(5.0f, 1, 1);
        outputGradient.set(6.0f, 1, 2);

        outputGradient.set(7.0f, 2, 0);
        outputGradient.set(8.0f, 2, 1);
        outputGradient.set(9.0f, 2, 2);

        Tensor weightGradient = embedding.backward(tokenIds, outputGradient);

        assertEquals(5, weightGradient.shape(0));
        assertEquals(3, weightGradient.shape(1));

        assertEquals(0.0f, weightGradient.get(0, 0));
        assertEquals(0.0f, weightGradient.get(0, 1));
        assertEquals(0.0f, weightGradient.get(0, 2));

        assertEquals(4.0f, weightGradient.get(1, 0));
        assertEquals(5.0f, weightGradient.get(1, 1));
        assertEquals(6.0f, weightGradient.get(1, 2));

        assertEquals(8.0f, weightGradient.get(2, 0));
        assertEquals(10.0f, weightGradient.get(2, 1));
        assertEquals(12.0f, weightGradient.get(2, 2));
    }
}

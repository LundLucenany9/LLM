package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class EmbeddingTest {

    @Test
    void initializesWithCorrectShape() {
        Embedding embedding = new Embedding(10, 4);

        assertEquals(2, embedding.getWeights().rank());
        assertEquals(10, embedding.getWeights().shape(0));
        assertEquals(4, embedding.getWeights().shape(1));
    }

    @Test
    void returnsVectorForSingleToken() {
        Embedding embedding = new Embedding(10, 4);
        Tensor weights = embedding.getWeights();

        weights.set(1.0f, 3, 0);
        weights.set(2.0f, 3, 1);
        weights.set(3.0f, 3, 2);
        weights.set(4.0f, 3, 3);

        Tensor output = embedding.forward(new int[]{3});

        assertEquals(2, output.rank());
        assertEquals(1, output.shape(0));
        assertEquals(4, output.shape(1));
        assertEquals(1.0f, output.get(0, 0));
        assertEquals(2.0f, output.get(0, 1));
        assertEquals(3.0f, output.get(0, 2));
        assertEquals(4.0f, output.get(0, 3));
    }

    @Test
    void returnsVectorsForMultipleTokens() {
        Embedding embedding = new Embedding(10, 2);
        Tensor weights = embedding.getWeights();

        weights.set(1.0f, 2, 0);
        weights.set(2.0f, 2, 1);
        weights.set(3.0f, 5, 0);
        weights.set(4.0f, 5, 1);

        Tensor output = embedding.forward(new int[]{2, 5});

        assertEquals(2, output.shape(0));
        assertEquals(2, output.shape(1));
        assertEquals(1.0f, output.get(0, 0));
        assertEquals(2.0f, output.get(0, 1));
        assertEquals(3.0f, output.get(1, 0));
        assertEquals(4.0f, output.get(1, 1));
    }

    @Test
    void sameTokenReturnsSameVector() {
        Embedding embedding = new Embedding(10, 3);
        Tensor weights = embedding.getWeights();

        weights.set(1.0f, 7, 0);
        weights.set(2.0f, 7, 1);
        weights.set(3.0f, 7, 2);

        Tensor output = embedding.forward(new int[]{7, 7});

        for (int i = 0; i < 3; i++) {
            assertEquals(output.get(0, i), output.get(1, i));
        }
    }

    @Test
    void rejectsNegativeTokenId() {
        Embedding embedding = new Embedding(10, 4);

        assertThrows(IllegalArgumentException.class,
                () -> embedding.forward(new int[]{-1}));
    }

    @Test
    void rejectsTokenIdOutsideVocabulary() {
        Embedding embedding = new Embedding(10, 4);

        assertThrows(IllegalArgumentException.class,
                () -> embedding.forward(new int[]{10}));
    }
}

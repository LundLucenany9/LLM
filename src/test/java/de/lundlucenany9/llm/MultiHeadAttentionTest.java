package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class MultiHeadAttentionTest {

    @Test
    void outputHasSameShapeAsInput() {
        MultiHeadAttention attention = new MultiHeadAttention(8, 2);

        Tensor input = new Tensor(3, 8);
        Tensor output = attention.forward(input);

        assertEquals(2, output.rank());
        assertEquals(3, output.shape(0));
        assertEquals(8, output.shape(1));
    }

    @Test
    void attentionCanProcessMultipleTokens() {
        MultiHeadAttention attention = new MultiHeadAttention(8, 2);

        Tensor input = new Tensor(4, 8);

        Tensor output = attention.forward(input);

        assertEquals(4, output.shape(0));
        assertEquals(8, output.shape(1));
    }

    @Test
    void rejectsWrongInputShape() {
        MultiHeadAttention attention = new MultiHeadAttention(8, 2);

        Tensor input = new Tensor(3, 7);

        assertThrows(
                IllegalArgumentException.class,
                () -> attention.forward(input)
        );
    }

    @Test
    void rejectsEmbeddingSizeNotDivisibleByNumberOfHeads() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new MultiHeadAttention(8, 3)
        );
    }

    @Test
    void rejectsInvalidNumberOfHeads() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new MultiHeadAttention(8, 0)
        );
    }

    @Test
    void rejectsInvalidEmbeddingSize() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new MultiHeadAttention(0, 2)
        );
    }

    @Test
    void causalMaskBlocksFutureTokens() {
        Tensor mask = MultiHeadAttention.createCausalMask(3);

        assertEquals(0.0f, mask.get(0, 0));
        assertEquals(Float.NEGATIVE_INFINITY, mask.get(0, 1));
        assertEquals(Float.NEGATIVE_INFINITY, mask.get(0, 2));

        assertEquals(0.0f, mask.get(1, 0));
        assertEquals(0.0f, mask.get(1, 1));
        assertEquals(Float.NEGATIVE_INFINITY, mask.get(1, 2));

        assertEquals(0.0f, mask.get(2, 0));
        assertEquals(0.0f, mask.get(2, 1));
        assertEquals(0.0f, mask.get(2, 2));
    }

    @Test
    void causalMaskRejectsInvalidSequenceLength() {
        assertThrows(
                IllegalArgumentException.class,
                () -> MultiHeadAttention.createCausalMask(0)
        );
    }
}
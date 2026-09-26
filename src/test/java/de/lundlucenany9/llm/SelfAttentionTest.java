package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SelfAttentionTest {

    @Test
    void outputHasSameShapeAsInput() {
        SelfAttention attention = new SelfAttention(4);

        Tensor input = new Tensor(3, 4);
        Tensor output = attention.forward(input);

        assertEquals(2, output.rank());
        assertEquals(3, output.shape(0));
        assertEquals(4, output.shape(1));
    }

    @Test
    void attentionCanProcessMultipleTokens() {
        SelfAttention attention = new SelfAttention(4);

        Tensor input = new Tensor(2, 4);
        input.set(1.0f, 0, 0);
        input.set(2.0f, 0, 1);
        input.set(3.0f, 0, 2);
        input.set(4.0f, 0, 3);
        input.set(5.0f, 1, 0);
        input.set(6.0f, 1, 1);
        input.set(7.0f, 1, 2);
        input.set(8.0f, 1, 3);

        Tensor output = attention.forward(input);

        assertEquals(2, output.shape(0));
        assertEquals(4, output.shape(1));
    }

    @Test
    void rejectsWrongInputShape() {
        SelfAttention attention = new SelfAttention(4);
        Tensor input = new Tensor(2, 5);

        assertThrows(IllegalArgumentException.class, () -> attention.forward(input));
    }

    @Test
    void attentionWeightsSumToOne() {
        SelfAttention attention = new SelfAttention(3);

        Tensor input = new Tensor(2, 3);
        Tensor weights = attention.computeAttentionWeights(input);

        for (int row = 0; row < weights.shape(0); row++) {
            assertEquals(1.0f, weights.get(row, 0) + weights.get(row, 1), 0.0001f);
        }
    }
}

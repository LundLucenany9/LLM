package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class PositionalEncodingTest {

    @Test
    void initializesWithCorrectShape() {
        PositionalEncoding encoding = new PositionalEncoding(4, 10);

        assertEquals(2, encoding.getEncoding().rank());
        assertEquals(10, encoding.getEncoding().shape(0));
        assertEquals(4, encoding.getEncoding().shape(1));
    }

    @Test
    void firstPositionHasExpectedValues() {
        PositionalEncoding encoding = new PositionalEncoding(4, 10);
        Tensor positions = encoding.getEncoding();

        assertEquals(0.0f, positions.get(0, 0), 0.0001f);
        assertEquals(1.0f, positions.get(0, 1), 0.0001f);
        assertEquals(0.0f, positions.get(0, 2), 0.0001f);
        assertEquals(1.0f, positions.get(0, 3), 0.0001f);
    }

    @Test
    void usesSinCosPatternForSecondPosition() {
        PositionalEncoding encoding = new PositionalEncoding(4, 10);
        Tensor positions = encoding.getEncoding();

        assertEquals(Math.sin(1.0), positions.get(1, 0), 0.0001f);
        assertEquals(Math.cos(1.0), positions.get(1, 1), 0.0001f);
        assertEquals(Math.sin(0.01), positions.get(1, 2), 0.0001f);
        assertEquals(Math.cos(0.01), positions.get(1, 3), 0.0001f);
    }

    @Test
    void addsPositionEncodingToInput() {
        PositionalEncoding encoding = new PositionalEncoding(4, 10);

        Tensor input = new Tensor(2, 4);
        input.fill(1.0f);

        Tensor output = encoding.forward(input);

        assertEquals(1.0f, output.get(0, 0), 0.0001f);
        assertEquals(2.0f, output.get(0, 1), 0.0001f);
        assertEquals(1.0f, output.get(0, 2), 0.0001f);
        assertEquals(2.0f, output.get(0, 3), 0.0001f);

        assertEquals(1.0f + (float) Math.sin(1.0), output.get(1, 0), 0.0001f);
    }

    @Test
    void rejectsSequenceLongerThanMaximum() {
        PositionalEncoding encoding = new PositionalEncoding(4, 2);
        Tensor input = new Tensor(3, 4);

        assertThrows(IllegalArgumentException.class, () -> encoding.forward(input));
    }

    @Test
    void rejectsWrongEmbeddingSize() {
        PositionalEncoding encoding = new PositionalEncoding(4, 10);
        Tensor input = new Tensor(2, 3);

        assertThrows(IllegalArgumentException.class, () -> encoding.forward(input));
    }

    @Test
    void backwardInputEqualsOutput() {
        PositionalEncoding encoding = new PositionalEncoding(4, 10);

        Tensor input = new Tensor(2, 4);
        input.fill(1.0f);

        Tensor output = encoding.backward(input);

        assertEquals(input, output);
    }
}

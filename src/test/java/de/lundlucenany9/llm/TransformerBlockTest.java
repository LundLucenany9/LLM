package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TransformerBlockTest {

    @Test
    void outputHasSameShapeAsInput() {
        TransformerBlock block = new TransformerBlock(8, 2, 32);

        Tensor input = new Tensor(3, 8);
        Tensor output = block.forward(input);

        assertEquals(2, output.rank());
        assertEquals(3, output.shape(0));
        assertEquals(8, output.shape(1));
    }

    @Test
    void blockCanProcessMultipleTokens() {
        TransformerBlock block = new TransformerBlock(8, 2, 32);

        Tensor input = new Tensor(5, 8);
        Tensor output = block.forward(input);

        assertEquals(5, output.shape(0));
        assertEquals(8, output.shape(1));
    }

    @Test
    void rejectsWrongInputSize() {
        TransformerBlock block = new TransformerBlock(8, 2, 32);

        Tensor input = new Tensor(3, 7);

        assertThrows(
                IllegalArgumentException.class,
                () -> block.forward(input)
        );
    }

    @Test
    void rejectsInvalidEmbeddingSize() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new TransformerBlock(0, 2, 32)
        );
    }

    @Test
    void rejectsInvalidNumberOfHeads() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new TransformerBlock(8, 0, 32)
        );
    }

    @Test
    void rejectsInvalidHiddenSize() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new TransformerBlock(8, 2, 0)
        );
    }

    @Test
    void rejectsEmbeddingSizeNotDivisibleByNumberOfHeads() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new TransformerBlock(8, 3, 32)
        );
    }
}
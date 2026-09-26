package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class FeedForwardNetworkTest {

    @Test
    void outputHasSameShapeAsInput() {
        FeedForwardNetwork network = new FeedForwardNetwork(8, 32);

        Tensor input = new Tensor(3, 8);
        Tensor output = network.forward(input);

        assertEquals(2, output.rank());
        assertEquals(3, output.shape(0));
        assertEquals(8, output.shape(1));
    }

    @Test
    void networkCanProcessMultipleTokens() {
        FeedForwardNetwork network = new FeedForwardNetwork(8, 32);

        Tensor input = new Tensor(5, 8);
        Tensor output = network.forward(input);

        assertEquals(5, output.shape(0));
        assertEquals(8, output.shape(1));
    }

    @Test
    void rejectsWrongInputSize() {
        FeedForwardNetwork network = new FeedForwardNetwork(8, 32);

        Tensor input = new Tensor(3, 7);

        assertThrows(
                IllegalArgumentException.class,
                () -> network.forward(input)
        );
    }

    @Test
    void rejectsNonPositiveEmbeddingSize() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new FeedForwardNetwork(0, 32)
        );
    }

    @Test
    void rejectsNonPositiveHiddenSize() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new FeedForwardNetwork(8, 0)
        );
    }
}
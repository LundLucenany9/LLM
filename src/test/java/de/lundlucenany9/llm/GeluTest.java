package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class GeluTest {

    @Test
    void zeroRemainsZero() {
        Tensor input = new Tensor(1);
        input.set(0.0f, 0);

        Tensor output = Gelu.forward(input);

        assertEquals(0.0f, output.get(0), 0.000001f);
    }

    @Test
    void positiveValuesAreMostlyPreserved() {
        Tensor input = new Tensor(2);
        input.set(1.0f, 0);
        input.set(2.0f, 1);

        Tensor output = Gelu.forward(input);

        assertEquals(0.8412f, output.get(0), 0.001f);
        assertEquals(1.9546f, output.get(1), 0.001f);
    }

    @Test
    void negativeValuesAreSuppressed() {
        Tensor input = new Tensor(2);
        input.set(-1.0f, 0);
        input.set(-2.0f, 1);

        Tensor output = Gelu.forward(input);

        assertEquals(-0.1588f, output.get(0), 0.001f);
        assertEquals(-0.0454f, output.get(1), 0.001f);
    }

    @Test
    void doesNotModifyInput() {
        Tensor input = new Tensor(3);
        input.set(-1.0f, 0);
        input.set(0.5f, 1);
        input.set(2.0f, 2);

        Gelu.forward(input);

        assertEquals(-1.0f, input.get(0));
        assertEquals(0.5f, input.get(1));
        assertEquals(2.0f, input.get(2));
    }

    @Test
    void rejectsNonOneDimensionalInput() {
        Tensor input = new Tensor(2, 3);

        org.junit.jupiter.api.Assertions.assertThrows(
                IllegalArgumentException.class,
                () -> Gelu.forward(input)
        );
    }
}
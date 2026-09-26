package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CrossEntropyLossTest {

    @Test
    void lossIsLowWhenCorrectTokenHasHighLogit() {
        Tensor logits = new Tensor(1, 3);

        logits.set(0.0f, 0, 0);
        logits.set(0.0f, 0, 1);
        logits.set(10.0f, 0, 2);

        int[] targets = {2};

        float loss = CrossEntropyLoss.forward(logits, targets);

        assertEquals(0.0f, loss, 0.0001f);
    }

    @Test
    void lossIsHigherWhenCorrectTokenHasLowLogit() {
        Tensor logits = new Tensor(1, 3);

        logits.set(10.0f, 0, 0);
        logits.set(0.0f, 0, 1);
        logits.set(0.0f, 0, 2);

        int[] targets = {2};

        float loss = CrossEntropyLoss.forward(logits, targets);

        assertEquals(10.0001f, loss, 0.001f);
    }

    @Test
    void lossCanHandleMultipleTokens() {
        Tensor logits = new Tensor(2, 3);

        logits.set(10.0f, 0, 0);
        logits.set(0.0f, 0, 1);
        logits.set(0.0f, 0, 2);

        logits.set(0.0f, 1, 0);
        logits.set(10.0f, 1, 1);
        logits.set(0.0f, 1, 2);

        int[] targets = {0, 1};

        float loss = CrossEntropyLoss.forward(logits, targets);

        assertEquals(0.0001f, loss, 0.001f);
    }

    @Test
    void rejectsWrongNumberOfTargets() {
        Tensor logits = new Tensor(2, 3);

        int[] targets = {0};

        assertThrows(
                IllegalArgumentException.class,
                () -> CrossEntropyLoss.forward(logits, targets)
        );
    }

    @Test
    void rejectsTargetOutsideVocabulary() {
        Tensor logits = new Tensor(1, 3);

        int[] targets = {3};

        assertThrows(
                IllegalArgumentException.class,
                () -> CrossEntropyLoss.forward(logits, targets)
        );
    }

    @Test
    void rejectsNegativeTarget() {
        Tensor logits = new Tensor(1, 3);

        int[] targets = {-1};

        assertThrows(
                IllegalArgumentException.class,
                () -> CrossEntropyLoss.forward(logits, targets)
        );
    }

    @Test
    void rejectsNonTwoDimensionalLogits() {
        Tensor logits = new Tensor(3);

        int[] targets = {0, 1, 2};

        assertThrows(
                IllegalArgumentException.class,
                () -> CrossEntropyLoss.forward(logits, targets)
        );
    }
}
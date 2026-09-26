package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LanguageModelHeadTest {

    @Test
    void outputHasVocabularySize() {
        LanguageModelHead head = new LanguageModelHead(8, 100);

        Tensor input = new Tensor(3, 8);
        Tensor output = head.forward(input);

        assertEquals(2, output.rank());
        assertEquals(3, output.shape(0));
        assertEquals(100, output.shape(1));
    }

    @Test
    void headCanProcessMultipleTokens() {
        LanguageModelHead head = new LanguageModelHead(8, 100);

        Tensor input = new Tensor(5, 8);
        Tensor output = head.forward(input);

        assertEquals(5, output.shape(0));
        assertEquals(100, output.shape(1));
    }

    @Test
    void rejectsWrongInputSize() {
        LanguageModelHead head = new LanguageModelHead(8, 100);

        Tensor input = new Tensor(3, 7);

        assertThrows(
                IllegalArgumentException.class,
                () -> head.forward(input)
        );
    }

    @Test
    void rejectsInvalidEmbeddingSize() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new LanguageModelHead(0, 100)
        );
    }

    @Test
    void rejectsInvalidVocabularySize() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new LanguageModelHead(8, 0)
        );
    }
}
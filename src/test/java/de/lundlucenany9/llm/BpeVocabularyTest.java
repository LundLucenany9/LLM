package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class BpeVocabularyTest {

    @Test
    void storesTokensAndMerges() {
        List<String> tokens = List.of("a", "b", "ab");
        List<BpeMerge> merges = List.of(new BpeMerge(0, 1, 2));

        BpeVocabulary vocabulary = new BpeVocabulary(tokens, merges);

        assertEquals(3, vocabulary.size());
        assertEquals("ab", vocabulary.token(2));
        assertEquals(tokens, vocabulary.tokens());
        assertEquals(merges, vocabulary.merges());
    }

    @Test
    void rejectsInvalidTokenId() {
        BpeVocabulary vocabulary = new BpeVocabulary(
                List.of("a"),
                List.of()
        );

        assertThrows(
                IllegalArgumentException.class,
                () -> vocabulary.token(1)
        );
    }

    @Test
    void rejectsMergeReferencingUnknownToken() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new BpeVocabulary(
                        List.of("a", "b"),
                        List.of(new BpeMerge(0, 1, 2))
                )
        );
    }

    @Test
    void rejectsEmptyVocabularyToken() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new BpeVocabulary(List.of(""), List.of())
        );
    }
}

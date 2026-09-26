package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class BpeTrainerTest {

    @Test
    void reservesSpecialTokensAndByteTokensAtStartOfVocabulary() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("ababab", "abab"), 262);

        assertEquals(
                List.of("<bos>", "<eos>", "<user>", "</user>", "<assistant>", "</assistant>"),
                vocabulary.tokens().subList(0, 6)
        );
        assertEquals(262, vocabulary.size());
    }

    @Test
    void learnsMultipleMergesInOrder() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("abababab"), 264);

        assertEquals(262, vocabulary.merges().get(0).mergedTokenId());
        assertEquals(263, vocabulary.merges().get(1).mergedTokenId());
        assertEquals(
                List.of(new BpeMerge(103, 104, 262), new BpeMerge(262, 262, 263)),
                vocabulary.merges()
        );
    }

    @Test
    void specialTokensAreNotSplitIntoCharacters() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("<bos> hello <eos>"), 262);

        assertEquals("<bos>", vocabulary.token(0));
        assertEquals("<eos>", vocabulary.token(1));
    }

    @Test
    void doesNotCreateMergesAcrossWhitespace() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("ab ab"), 263);

        assertEquals(List.of(new BpeMerge(103, 104, 262)), vocabulary.merges());
    }

    @Test
    void supportsUnicodeCodePoints() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("😀😀"), 266);

        assertEquals(266, vocabulary.size());
        assertEquals(262, vocabulary.merges().get(0).mergedTokenId());
    }

    @Test
    void targetVocabularySizeIncludesByteTokens() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("abc"), 262);

        assertEquals(262, vocabulary.size());
    }

    @Test
    void rejectsTargetVocabularySmallerThanBaseVocabulary() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new BpeTrainer().train(List.of("abc"), 261)
        );
    }
}

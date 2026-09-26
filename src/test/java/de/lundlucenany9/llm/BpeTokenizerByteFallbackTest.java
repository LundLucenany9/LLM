package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class BpeTokenizerByteFallbackTest {

    @Test
    void roundTripsTextContainingUnseenUnicode() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("hello world"), 262);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        String text = "hello 世界";

        assertEquals(text, tokenizer.decode(tokenizer.encode(text)));
    }

    @Test
    void knownTextStillUsesLearnedBpeTokens() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("abababab"), 264);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        assertArrayEquals(new int[]{263, 263}, tokenizer.encode("abababab"));
    }
}

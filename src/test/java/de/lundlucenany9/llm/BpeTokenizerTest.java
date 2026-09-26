package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class BpeTokenizerTest {

    @Test
    void encodesUsingLearnedMerges() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("abababab"), 264);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        assertArrayEquals(new int[]{263, 263}, tokenizer.encode("abababab"));
    }

    @Test
    void encodesSpecialTokens() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("hello"), 262);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        assertArrayEquals(
                new int[]{0, 2, 4, 5, 1},
                tokenizer.encode("<bos><user><assistant></assistant><eos>")
        );
    }

    @Test
    void decodeRestoresOriginalText() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("hello hello"), 270);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        String text = "<bos>hello hello<eos>";

        assertEquals(text, tokenizer.decode(tokenizer.encode(text)));
    }

    @Test
    void unseenCharactersUseByteFallback() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("abc"), 262);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        assertEquals("d", tokenizer.decode(tokenizer.encode("d")));
    }

    @Test
    void rejectsUnknownTokenIdDuringDecode() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("abc"), 262);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        assertThrows(
                IllegalArgumentException.class,
                () -> tokenizer.decode(new int[]{vocabulary.size()})
        );
    }
}

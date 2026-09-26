package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TokenizerTest {

    @Test
    void encodeAndDecodeAreInverseForKnownCharacters() {
        Tokenizer tokenizer = new CharacterTokenizer();
        String text = "Hello, World! 123";

        int[] tokenIds = tokenizer.encode(text);

        assertEquals(text, tokenizer.decode(tokenIds));
    }

    @Test
    void unknownCharactersUseUnknownToken() {
        Tokenizer tokenizer = new CharacterTokenizer();

        assertArrayEquals(new int[]{1}, tokenizer.encode("ä"));
        assertEquals("�", tokenizer.decode(new int[]{1}));
    }

    @Test
    void vocabularySizeIncludesReservedTokenIds() {
        Tokenizer tokenizer = new CharacterTokenizer();

        assertEquals(77, tokenizer.vocabularySize());
    }

    @Test
    void nullInputIsRejected() {
        Tokenizer tokenizer = new CharacterTokenizer();

        assertThrows(IllegalArgumentException.class, () -> tokenizer.encode(null));
        assertThrows(IllegalArgumentException.class, () -> tokenizer.decode(null));
    }

    @Test
    void unknownTokenIdIsRejected() {
        Tokenizer tokenizer = new CharacterTokenizer();

        assertThrows(IllegalArgumentException.class, () -> tokenizer.decode(new int[]{-1}));
        assertThrows(IllegalArgumentException.class,
                () -> tokenizer.decode(new int[]{tokenizer.vocabularySize()}));
    }
}

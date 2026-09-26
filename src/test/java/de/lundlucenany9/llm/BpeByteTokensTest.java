package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class BpeByteTokensTest {

    @Test
    void mapsEveryByteToUniqueToken() {
        for (int value = 0; value < 256; value++) {
            assertEquals(value, BpeByteTokens.value(BpeByteTokens.token(value)));
        }
    }
}

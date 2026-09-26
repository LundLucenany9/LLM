package de.lundlucenany9.llm;

import java.util.HashMap;
import java.util.Map;

public final class CharacterTokenizer implements Tokenizer {

    private final Map<Character, Integer> tokenIds = new HashMap<>();
    private final char[] tokens;

    public CharacterTokenizer() {
        String vocabulary = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'\"()-\n";
        tokens = vocabulary.toCharArray();

        for (int i = 0; i < tokens.length; i++) {
            tokenIds.put(tokens[i], i + 2);
        }
    }

    public int[] encode(String text) {
        if (text == null) {
            throw new IllegalArgumentException("Text must not be null");
        }

        int[] result = new int[text.length()];
        for (int i = 0; i < text.length(); i++) {
            result[i] = tokenIds.getOrDefault(text.charAt(i), 1);
        }
        return result;
    }

    public String decode(int[] tokenIds) {
        if (tokenIds == null) {
            throw new IllegalArgumentException("Token IDs must not be null");
        }

        StringBuilder result = new StringBuilder(tokenIds.length);
        for (int tokenId : tokenIds) {
            if (tokenId == 1) {
                result.append('\uFFFD');
            } else if (tokenId >= 2 && tokenId < tokens.length + 2) {
                result.append(tokens[tokenId - 2]);
            } else {
                throw new IllegalArgumentException("Unknown token ID: " + tokenId);
            }
        }
        return result.toString();
    }

    public int vocabularySize() {
        return tokens.length + 2;
    }
}

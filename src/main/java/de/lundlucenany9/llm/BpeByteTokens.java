package de.lundlucenany9.llm;

final class BpeByteTokens {

    static final int COUNT = 256;
    private static final char BASE = '\uE000';

    private BpeByteTokens() {
    }

    static String token(int value) {
        if (value < 0 || value >= COUNT) {
            throw new IllegalArgumentException("Byte value must be between 0 and 255");
        }
        return String.valueOf((char) (BASE + value));
    }

    static int value(String token) {
        if (token == null || token.length() != 1) {
            return -1;
        }
        int value = token.charAt(0) - BASE;
        return value >= 0 && value < COUNT ? value : -1;
    }
}

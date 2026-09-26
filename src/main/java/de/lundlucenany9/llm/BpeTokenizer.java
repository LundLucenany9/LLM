package de.lundlucenany9.llm;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public final class BpeTokenizer implements Tokenizer {

    private final BpeVocabulary vocabulary;
    private final Map<String, Integer> tokenIds;

    public BpeTokenizer(BpeVocabulary vocabulary) {
        if (vocabulary == null) {
            throw new IllegalArgumentException("Vocabulary must not be null");
        }

        this.vocabulary = vocabulary;
        this.tokenIds = new HashMap<>();
        for (int i = 0; i < vocabulary.size(); i++) {
            tokenIds.put(vocabulary.token(i), i);
        }
    }

    @Override
    public int[] encode(String text) {
        if (text == null) {
            throw new IllegalArgumentException("Text must not be null");
        }

        List<Integer> sequence = new ArrayList<>();
        int offset = 0;

        while (offset < text.length()) {
            String specialToken = findSpecialTokenAt(text, offset);
            if (specialToken != null) {
                sequence.add(tokenIds.get(specialToken));
                offset += specialToken.length();
                continue;
            }

            int codePoint = text.codePointAt(offset);
            String character = new String(Character.toChars(codePoint));
            sequence.addAll(encodeAsBytes(character));
            offset += Character.charCount(codePoint);
        }

        for (BpeMerge merge : vocabulary.merges()) {
            mergePair(sequence, merge.leftTokenId(), merge.rightTokenId(), merge.mergedTokenId());
        }

        int[] result = new int[sequence.size()];
        for (int i = 0; i < sequence.size(); i++) {
            result[i] = sequence.get(i);
        }
        return result;
    }

    @Override
    public String decode(int[] tokenIds) {
        if (tokenIds == null) {
            throw new IllegalArgumentException("Token IDs must not be null");
        }

        StringBuilder result = new StringBuilder();
        List<Byte> byteBuffer = new ArrayList<>();

        for (int tokenId : tokenIds) {
            String token = vocabulary.token(tokenId);
            if (appendByteToken(byteBuffer, token)) {
                continue;
            }

            flushBytes(result, byteBuffer);
            result.append(token);
        }

        flushBytes(result, byteBuffer);
        return result.toString();
    }

    @Override
    public int vocabularySize() {
        return vocabulary.size();
    }

    private boolean appendByteToken(List<Byte> byteBuffer, String token) {
        for (int i = 0; i < token.length(); i++) {
            int byteValue = BpeByteTokens.value(String.valueOf(token.charAt(i)));
            if (byteValue < 0) {
                return false;
            }
            byteBuffer.add((byte) byteValue);
        }
        return true;
    }

    private void flushBytes(StringBuilder result, List<Byte> byteBuffer) {
        if (byteBuffer.isEmpty()) {
            return;
        }

        byte[] bytes = new byte[byteBuffer.size()];
        for (int i = 0; i < byteBuffer.size(); i++) {
            bytes[i] = byteBuffer.get(i);
        }
        result.append(new String(bytes, StandardCharsets.UTF_8));
        byteBuffer.clear();
    }

    private List<Integer> encodeAsBytes(String text) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        List<Integer> result = new ArrayList<>(bytes.length);

        for (byte value : bytes) {
            int unsignedValue = value & 0xFF;
            Integer tokenId = tokenIds.get(BpeByteTokens.token(unsignedValue));
            if (tokenId == null) {
                throw new IllegalArgumentException("Vocabulary is missing byte token: " + unsignedValue);
            }
            result.add(tokenId);
        }

        return result;
    }

    private String findSpecialTokenAt(String text, int offset) {
        for (String specialToken : BpeTrainer.SPECIAL_TOKENS) {
            if (text.startsWith(specialToken, offset)) {
                return specialToken;
            }
        }
        return null;
    }

    private void mergePair(
            List<Integer> sequence,
            int leftTokenId,
            int rightTokenId,
            int mergedTokenId
    ) {
        for (int i = 0; i + 1 < sequence.size();) {
            if (sequence.get(i) == leftTokenId && sequence.get(i + 1) == rightTokenId) {
                sequence.set(i, mergedTokenId);
                sequence.remove(i + 1);
            } else {
                i++;
            }
        }
    }
}

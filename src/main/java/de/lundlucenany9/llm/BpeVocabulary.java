package de.lundlucenany9.llm;

import java.util.ArrayList;
import java.util.List;

public final class BpeVocabulary {

    private final List<String> tokens;
    private final List<BpeMerge> merges;

    public BpeVocabulary(List<String> tokens, List<BpeMerge> merges) {
        if (tokens == null || merges == null) {
            throw new IllegalArgumentException("Tokens and merges must not be null");
        }

        this.tokens = List.copyOf(tokens);
        this.merges = List.copyOf(merges);

        validate();
    }

    public int size() {
        return tokens.size();
    }

    public String token(int tokenId) {
        if (tokenId < 0 || tokenId >= tokens.size()) {
            throw new IllegalArgumentException("Unknown token ID: " + tokenId);
        }
        return tokens.get(tokenId);
    }

    public List<String> tokens() {
        return tokens;
    }

    public List<BpeMerge> merges() {
        return merges;
    }

    private void validate() {
        for (int i = 0; i < tokens.size(); i++) {
            if (tokens.get(i) == null || tokens.get(i).isEmpty()) {
                throw new IllegalArgumentException("Vocabulary tokens must not be null or empty");
            }
        }

        for (int i = 0; i < merges.size(); i++) {
            BpeMerge merge = merges.get(i);

            if (merge.leftTokenId() >= tokens.size()
                    || merge.rightTokenId() >= tokens.size()
                    || merge.mergedTokenId() >= tokens.size()) {
                throw new IllegalArgumentException(
                        "Merge references a token outside the vocabulary: " + merge
                );
            }

            if (i > 0 && merge.mergedTokenId() <= merges.get(i - 1).mergedTokenId()) {
                throw new IllegalArgumentException(
                        "Merged token IDs must increase with merge order"
                );
            }
        }
    }
}

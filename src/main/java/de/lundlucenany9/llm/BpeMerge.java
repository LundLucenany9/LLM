package de.lundlucenany9.llm;

public record BpeMerge(int leftTokenId, int rightTokenId, int mergedTokenId) {

    public BpeMerge {
        if (leftTokenId < 0 || rightTokenId < 0 || mergedTokenId < 0) {
            throw new IllegalArgumentException("Token IDs must not be negative");
        }
    }
}

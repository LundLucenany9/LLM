package de.lundlucenany9.llm;

import java.util.Arrays;

public final class Generator {

    private final LanguageModel model;
    private final Tokenizer tokenizer;

    public Generator(LanguageModel model, Tokenizer tokenizer) {
        if (model == null || tokenizer == null) {
            throw new IllegalArgumentException(
                    "Model and tokenizer must not be null"
            );
        }

        this.model = model;
        this.tokenizer = tokenizer;
    }

    public String generate(String prompt, int maxNewTokens) {
        if (prompt == null) {
            throw new IllegalArgumentException("Prompt must not be null");
        }
        if (maxNewTokens < 0) {
            throw new IllegalArgumentException(
                    "Maximum number of new tokens must not be negative"
            );
        }

        int[] promptTokens = tokenizer.encode(prompt);

        if (promptTokens.length == 0) {
            if (maxNewTokens == 0) {
                return "";
            }

            throw new IllegalArgumentException(
                    "Prompt must contain at least one token"
            );
        }

        int maximumSequenceLength = promptTokens.length + maxNewTokens;
        if (maximumSequenceLength > model.getMaxSequenceLength()) {
            throw new IllegalArgumentException(
                    "Generated sequence would exceed the maximum sequence length"
            );
        }

        if (maxNewTokens == 0) {
            return prompt;
        }

        int[] tokens = Arrays.copyOf(
                promptTokens,
                maximumSequenceLength
        );

        int currentLength = promptTokens.length;

        for (int i = 0; i < maxNewTokens; i++) {
            int[] currentTokens = Arrays.copyOf(tokens, currentLength);
            Tensor logits = model.forward(currentTokens);

            int nextToken = argmax(
                    logits,
                    currentLength - 1
            );

            tokens[currentLength++] = nextToken;
        }

        return tokenizer.decode(Arrays.copyOf(tokens, currentLength));
    }

    private int argmax(Tensor logits, int row) {
        int vocabularySize = logits.shape(1);
        int bestToken = 1;
        float bestValue = logits.get(row, 1);

        for (int token = 2; token < vocabularySize; token++) {
            float value = logits.get(row, token);

            if (value > bestValue) {
                bestValue = value;
                bestToken = token;
            }
        }

        return bestToken;
    }
}
package de.lundlucenany9.llm;

import java.util.Random;

public class DataLoader {

    private final int[] tokens;
    private final int sequenceLength;
    private final int batchSize;
    private final int[] sequenceStarts;
    private int position;

    public DataLoader(
            int[] tokens,
            int sequenceLength,
            int batchSize,
            boolean shuffle
    ) {
        if (tokens == null || tokens.length == 0) {
            throw new IllegalArgumentException("Tokens must not be empty");
        }
        if (sequenceLength <= 0) {
            throw new IllegalArgumentException("Sequence length must be greater than zero");
        }
        if (batchSize <= 0) {
            throw new IllegalArgumentException("Batch size must be greater than zero");
        }
        if (tokens.length < sequenceLength + 1) {
            throw new IllegalArgumentException(
                    "Not enough tokens for a single input-target sequence"
            );
        }

        this.tokens = tokens.clone();
        this.sequenceLength = sequenceLength;
        this.batchSize = batchSize;

        int sequenceCount = (tokens.length - 1) / sequenceLength;
        this.sequenceStarts = new int[sequenceCount];

        for (int i = 0; i < sequenceCount; i++) {
            sequenceStarts[i] = i * sequenceLength;
        }

        if (shuffle) {
            shuffle(sequenceStarts);
        }
    }

    public boolean hasNext() {
        return position < sequenceStarts.length;
    }

    public void reset() {
        position = 0;
    }

    public Batch nextBatch() {
        if (!hasNext()) {
            throw new IllegalStateException("No batch is available");
        }

        int currentBatchSize = Math.min(
                batchSize,
                sequenceStarts.length - position
        );

        int[][] inputs = new int[currentBatchSize][sequenceLength];
        int[][] targets = new int[currentBatchSize][sequenceLength];

        for (int batchIndex = 0; batchIndex < currentBatchSize; batchIndex++) {
            int start = sequenceStarts[position++];

            System.arraycopy(tokens, start, inputs[batchIndex], 0, sequenceLength);
            System.arraycopy(tokens, start + 1, targets[batchIndex], 0, sequenceLength);
        }

        return new Batch(inputs, targets);
    }

    private void shuffle(int[] values) {
        Random random = new Random();

        for (int i = values.length - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);

            int temporary = values[i];
            values[i] = values[j];
            values[j] = temporary;
        }
    }

    public record Batch(int[][] inputs, int[][] targets) {
    }
}

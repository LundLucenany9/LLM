package de.lundlucenany9.llm;

public final class CrossEntropyLoss {

    private CrossEntropyLoss() {
    }

    public static float forward(Tensor logits, int[] targets) {
        if (logits.rank() != 2) {
            throw new IllegalArgumentException(
                    "Logits must be a 2D tensor"
            );
        }

        int sequenceLength = logits.shape(0);
        int vocabularySize = logits.shape(1);

        if (targets.length != sequenceLength) {
            throw new IllegalArgumentException(
                    "Number of targets must match sequence length"
            );
        }

        float totalLoss = 0.0f;

        for (int row = 0; row < sequenceLength; row++) {
            int target = targets[row];

            if (target < 0 || target >= vocabularySize) {
                throw new IllegalArgumentException(
                        "Target token is outside the vocabulary"
                );
            }

            float maxLogit = logits.get(row, 0);

            for (int column = 1; column < vocabularySize; column++) {
                maxLogit = Math.max(
                        maxLogit,
                        logits.get(row, column)
                );
            }

            float sumExp = 0.0f;

            for (int column = 0; column < vocabularySize; column++) {
                sumExp += (float) Math.exp(
                        logits.get(row, column) - maxLogit
                );
            }

            float logSumExp = maxLogit + (float) Math.log(sumExp);

            totalLoss += logSumExp - logits.get(row, target);
        }

        return totalLoss / sequenceLength;
    }

    public static Tensor backward(Tensor logits, int[] targets) {
        if (logits.rank() != 2) {
            throw new IllegalArgumentException(
                    "Logits must be a 2D tensor"
            );
        }

        int sequenceLength = logits.shape(0);
        int vocabularySize = logits.shape(1);

        if (targets.length != sequenceLength) {
            throw new IllegalArgumentException(
                    "Number of targets must match sequence length"
            );
        }

        Tensor gradient = new Tensor(
                sequenceLength,
                vocabularySize
        );

        for (int row = 0; row < sequenceLength; row++) {
            int target = targets[row];

            if (target < 0 || target >= vocabularySize) {
                throw new IllegalArgumentException(
                        "Target token is outside the vocabulary"
                );
            }

            float maxLogit = logits.get(row, 0);

            for (int column = 1; column < vocabularySize; column++) {
                maxLogit = Math.max(
                        maxLogit,
                        logits.get(row, column)
                );
            }

            float sumExp = 0.0f;

            for (int column = 0; column < vocabularySize; column++) {
                sumExp += (float) Math.exp(
                        logits.get(row, column) - maxLogit
                );
            }

            for (int column = 0; column < vocabularySize; column++) {

                float value = (float) Math.exp(
                        logits.get(row, column) - maxLogit
                ) / sumExp;

                if (column == target) {
                    value -= 1.0f;
                }

                gradient.set(
                        value / sequenceLength,
                        row,
                        column
                );
            }
        }

        return gradient;
    }
}
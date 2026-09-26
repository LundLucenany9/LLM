package de.lundlucenany9.llm;

import java.util.Arrays;
import java.util.Random;

final class CudaSampling {
    private CudaSampling() {
    }

    static int sample(float[] logits, SamplingConfig config, Random random) {
        if (logits.length == 0) {
            throw new IllegalArgumentException("Logits must not be empty");
        }

        if (config.topK() == 1) {
            return argmax(logits);
        }

        double maxLogit = Double.NEGATIVE_INFINITY;
        for (float logit : logits) {
            if (Float.isNaN(logit)) {
                throw new IllegalArgumentException("Logits contain NaN");
            }
            maxLogit = Math.max(maxLogit, logit);
        }

        double[] probabilities = new double[logits.length];
        double sum = 0.0;
        double temperature = config.temperature();

        for (int i = 0; i < logits.length; i++) {
            double value = Math.exp((logits[i] - maxLogit) / temperature);
            probabilities[i] = value;
            sum += value;
        }

        if (!(sum > 0.0) || !Double.isFinite(sum)) {
            return argmax(logits);
        }

        for (int i = 0; i < probabilities.length; i++) {
            probabilities[i] /= sum;
        }

        if (config.topK() > 0 && config.topK() < probabilities.length) {
            applyTopK(probabilities, config.topK());
        }

        if (config.topP() < 1.0f) {
            applyTopP(probabilities, config.topP());
        }

        double filteredSum = 0.0;
        for (double probability : probabilities) {
            filteredSum += probability;
        }

        if (!(filteredSum > 0.0) || !Double.isFinite(filteredSum)) {
            return argmax(logits);
        }

        double target = random.nextDouble() * filteredSum;
        double cumulative = 0.0;

        for (int i = 0; i < probabilities.length; i++) {
            cumulative += probabilities[i];
            if (target < cumulative) {
                return i;
            }
        }

        return argmax(logits);
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }

    private static void applyTopK(double[] probabilities, int k) {
        Integer[] indices = sortedIndices(probabilities);

        for (int i = k; i < indices.length; i++) {
            probabilities[indices[i]] = 0.0;
        }
    }

    private static void applyTopP(double[] probabilities, double topP) {
        Integer[] indices = sortedIndices(probabilities);
        double cumulative = 0.0;

        for (int i = 0; i < indices.length; i++) {
            int index = indices[i];
            cumulative += probabilities[index];

            if (cumulative >= topP) {
                for (int j = i + 1; j < indices.length; j++) {
                    probabilities[indices[j]] = 0.0;
                }
                break;
            }
        }
    }

    private static Integer[] sortedIndices(double[] probabilities) {
        Integer[] indices = new Integer[probabilities.length];
        for (int i = 0; i < indices.length; i++) {
            indices[i] = i;
        }
        Arrays.sort(indices, (a, b) -> Double.compare(probabilities[b], probabilities[a]));
        return indices;
    }
}

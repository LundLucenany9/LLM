package de.lundlucenany9.llm;

public class PositionalEncoding {

    private final int embeddingSize;
    private final int maxSequenceLength;
    private final Tensor encoding;

    public PositionalEncoding(int embeddingSize, int maxSequenceLength) {
        if (embeddingSize <= 0 || maxSequenceLength <= 0) {
            throw new IllegalArgumentException("Sizes must be greater than zero");
        }

        this.embeddingSize = embeddingSize;
        this.maxSequenceLength = maxSequenceLength;
        this.encoding = new Tensor(maxSequenceLength, embeddingSize);

        initializeEncoding();
    }

    private void initializeEncoding() {
        for (int position = 0; position < maxSequenceLength; position++) {
            for (int dimension = 0; dimension < embeddingSize; dimension += 2) {
                double angle = position / Math.pow(10000.0, (double) dimension / embeddingSize);

                encoding.set((float) Math.sin(angle), position, dimension);

                if (dimension + 1 < embeddingSize) {
                    encoding.set((float) Math.cos(angle), position, dimension + 1);
                }
            }
        }
    }

    public Tensor forward(Tensor input) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException("PositionalEncoding input must be 2D");
        }

        if (input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Input embedding size does not match positional encoding size");
        }

        if (input.shape(0) > maxSequenceLength) {
            throw new IllegalArgumentException("Input sequence is longer than the maximum sequence length");
        }

        Tensor output = new Tensor(input.shape());

        for (int position = 0; position < input.shape(0); position++) {
            for (int dimension = 0; dimension < embeddingSize; dimension++) {
                output.set(
                        input.get(position, dimension) + encoding.get(position, dimension),
                        position,
                        dimension
                );
            }
        }

        return output;
    }

    public Tensor backward(Tensor input) {
        return input;
    }

    public Tensor getEncoding() {
        return encoding;
    }
}

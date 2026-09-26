package de.lundlucenany9.llm;

public class LanguageModelHead {

    private final int embeddingSize;
    private final int vocabularySize;
    private final Linear projection;

    public LanguageModelHead(int embeddingSize, int vocabularySize) {
        if (embeddingSize <= 0) {
            throw new IllegalArgumentException(
                    "Embedding size must be greater than zero"
            );
        }

        if (vocabularySize <= 0) {
            throw new IllegalArgumentException(
                    "Vocabulary size must be greater than zero"
            );
        }

        this.embeddingSize = embeddingSize;
        this.vocabularySize = vocabularySize;
        this.projection = new Linear(embeddingSize, vocabularySize);
    }

    public Tensor forward(Tensor input) {
        validateInput(input);

        return projection.forward(input);
    }

    public Tensor[] getParameters() {
        return projection.getParameters();
    }

    public Tensor[] getParameterGradients() {
        return projection.getParameterGradients();
    }

    private void validateInput(Tensor input) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException(
                    "Language model input must be 2D"
            );
        }

        if (input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException(
                    "Input size does not match embedding size"
            );
        }
    }

    Linear getProjection() { return projection; }

    public Tensor backward(Tensor input, Tensor outputGradient) {
        validateInput(input);

        if (outputGradient.rank() != 2
                || outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != vocabularySize) {
            throw new IllegalArgumentException(
                    "Output gradient has incorrect shape"
            );
        }

        return projection.backward(input, outputGradient);
    }
}
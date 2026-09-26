package de.lundlucenany9.llm;

public class FeedForwardNetwork {

    private final int embeddingSize;
    private final int hiddenSize;

    private final Linear inputProjection;
    private final Linear outputProjection;

    public FeedForwardNetwork(int embeddingSize, int hiddenSize) {
        if (embeddingSize <= 0) {
            throw new IllegalArgumentException(
                    "Embedding size must be greater than zero"
            );
        }

        if (hiddenSize <= 0) {
            throw new IllegalArgumentException(
                    "Hidden size must be greater than zero"
            );
        }

        this.embeddingSize = embeddingSize;
        this.hiddenSize = hiddenSize;

        this.inputProjection = new Linear(embeddingSize, hiddenSize);
        this.outputProjection = new Linear(hiddenSize, embeddingSize);
    }

    public Tensor forward(Tensor input) {
        validateInput(input);

        Tensor hidden = inputProjection.forward(input);
        Tensor activated = applyGelu(hidden);

        return outputProjection.forward(activated);
    }

    private Tensor applyGelu(Tensor input) {
        Tensor output = new Tensor(input.shape());

        for (int row = 0; row < input.shape(0); row++) {
            Tensor rowInput = new Tensor(hiddenSize);

            for (int i = 0; i < hiddenSize; i++) {
                rowInput.set(input.get(row, i), i);
            }

            Tensor rowOutput = Gelu.forward(rowInput);

            for (int i = 0; i < hiddenSize; i++) {
                output.set(rowOutput.get(i), row, i);
            }
        }

        return output;
    }

    public Tensor backward(Tensor input, Tensor outputGradient) {
        validateInput(input);

        if (outputGradient.rank() != 2
                || outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        Tensor hidden = inputProjection.forward(input);
        Tensor activated = applyGelu(hidden);

        Tensor activatedGradient = outputProjection.backward(activated, outputGradient);
        Tensor hiddenGradient = new Tensor(hidden.shape());

        for (int row = 0; row < hidden.shape(0); row++) {
            Tensor rowInput = new Tensor(hiddenSize);
            Tensor rowGradient = new Tensor(hiddenSize);

            for (int i = 0; i < hiddenSize; i++) {
                rowInput.set(hidden.get(row, i), i);
                rowGradient.set(activatedGradient.get(row, i), i);
            }

            Tensor rowInputGradient = Gelu.backward(rowInput, rowGradient);

            for (int i = 0; i < hiddenSize; i++) {
                hiddenGradient.set(rowInputGradient.get(i), row, i);
            }
        }

        return inputProjection.backward(input, hiddenGradient);
    }

    public Tensor[] getParameters() {
        Tensor[] inputParameters = inputProjection.getParameters();
        Tensor[] outputParameters = outputProjection.getParameters();

        return new Tensor[]{
                inputParameters[0], inputParameters[1],
                outputParameters[0], outputParameters[1]
        };
    }

    public Tensor[] getParameterGradients() {
        Tensor[] inputGradients = inputProjection.getParameterGradients();
        Tensor[] outputGradients = outputProjection.getParameterGradients();

        return new Tensor[]{
                inputGradients[0], inputGradients[1],
                outputGradients[0], outputGradients[1]
        };
    }

    Linear getInputProjection() { return inputProjection; }
    Linear getOutputProjection() { return outputProjection; }

    private void validateInput(Tensor input) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException(
                    "Feed-forward input must be 2D"
            );
        }

        if (input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException(
                    "Input size does not match embedding size"
            );
        }
    }
}
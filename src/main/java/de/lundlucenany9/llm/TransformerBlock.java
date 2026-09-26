package de.lundlucenany9.llm;

public class TransformerBlock {

    private final LayerNorm attentionNorm;
    private final Attention attention;
    private final LayerNorm feedForwardNorm;
    private final FeedForwardNetwork feedForward;

    public TransformerBlock(int embeddingSize, int numHeads, int hiddenSize) {
        if (embeddingSize <= 0) {
            throw new IllegalArgumentException(
                    "Embedding size must be greater than zero"
            );
        }

        if (numHeads <= 0) {
            throw new IllegalArgumentException(
                    "Number of heads must be greater than zero"
            );
        }

        if (hiddenSize <= 0) {
            throw new IllegalArgumentException(
                    "Hidden size must be greater than zero"
            );
        }

        if (embeddingSize % numHeads != 0) {
            throw new IllegalArgumentException(
                    "Embedding size must be divisible by number of heads"
            );
        }

        this.attentionNorm = new LayerNorm(embeddingSize);
        this.attention = new MultiHeadAttention(embeddingSize, numHeads);
        this.feedForwardNorm = new LayerNorm(embeddingSize);
        this.feedForward = new FeedForwardNetwork(embeddingSize, hiddenSize);
    }

    public Tensor forward(Tensor input) {
        validateInput(input);

        Tensor normalizedInput = attentionNorm.forward(input);
        Tensor attentionOutput = attention.forward(normalizedInput);
        Tensor afterAttention = input.add(attentionOutput);

        Tensor normalizedAttention = feedForwardNorm.forward(afterAttention);
        Tensor feedForwardOutput = feedForward.forward(normalizedAttention);

        return afterAttention.add(feedForwardOutput);
    }

    public Tensor backward(Tensor input, Tensor outputGradient) {
        validateInput(input);

        if (outputGradient.rank() != 2
                || outputGradient.shape(0) != input.shape(0)
                || outputGradient.shape(1) != input.shape(1)) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        Tensor normalizedInput = attentionNorm.forward(input);
        Tensor attentionOutput = attention.forward(normalizedInput);
        Tensor afterAttention = input.add(attentionOutput);

        Tensor normalizedAttention = feedForwardNorm.forward(afterAttention);
        Tensor feedForwardOutput = feedForward.forward(normalizedAttention);

        // Residual connection after the feed-forward network.
        Tensor afterAttentionGradient = feedForward.backward(
                normalizedAttention,
                outputGradient
        );
        Tensor feedForwardNormGradient = feedForwardNorm.backward(
                afterAttention,
                afterAttentionGradient
        );

        // The residual connection adds the gradient from the output directly.
        Tensor attentionOutputGradient = outputGradient.add(feedForwardNormGradient);

        Tensor normalizedInputGradient = attention.backward(
                normalizedInput,
                attentionOutputGradient
        );
        Tensor inputFromAttentionNorm = attentionNorm.backward(
                input,
                normalizedInputGradient
        );

        // The first residual connection also passes the gradient directly to input.
        return attentionOutputGradient.add(inputFromAttentionNorm);
    }

    public Tensor[] getParameters() {
        Tensor[] attentionNormParameters = attentionNorm.getParameters();
        Tensor[] attentionParameters = ((MultiHeadAttention) attention).getParameters();
        Tensor[] feedForwardNormParameters = feedForwardNorm.getParameters();
        Tensor[] feedForwardParameters = feedForward.getParameters();

        Tensor[] parameters = new Tensor[
                attentionNormParameters.length
                        + attentionParameters.length
                        + feedForwardNormParameters.length
                        + feedForwardParameters.length
        ];

        int index = 0;
        for (Tensor parameter : attentionNormParameters) parameters[index++] = parameter;
        for (Tensor parameter : attentionParameters) parameters[index++] = parameter;
        for (Tensor parameter : feedForwardNormParameters) parameters[index++] = parameter;
        for (Tensor parameter : feedForwardParameters) parameters[index++] = parameter;

        return parameters;
    }

    public Tensor[] getParameterGradients() {
        Tensor[] attentionNormGradients = attentionNorm.getParameterGradients();
        Tensor[] attentionGradients = ((MultiHeadAttention) attention).getParameterGradients();
        Tensor[] feedForwardNormGradients = feedForwardNorm.getParameterGradients();
        Tensor[] feedForwardGradients = feedForward.getParameterGradients();

        Tensor[] gradients = new Tensor[
                attentionNormGradients.length
                        + attentionGradients.length
                        + feedForwardNormGradients.length
                        + feedForwardGradients.length
        ];

        int index = 0;
        for (Tensor gradient : attentionNormGradients) gradients[index++] = gradient;
        for (Tensor gradient : attentionGradients) gradients[index++] = gradient;
        for (Tensor gradient : feedForwardNormGradients) gradients[index++] = gradient;
        for (Tensor gradient : feedForwardGradients) gradients[index++] = gradient;

        return gradients;
    }

    LayerNorm getAttentionNorm() { return attentionNorm; }
    MultiHeadAttention getAttention() { return (MultiHeadAttention) attention; }
    LayerNorm getFeedForwardNorm() { return feedForwardNorm; }
    FeedForwardNetwork getFeedForward() { return feedForward; }

    private void validateInput(Tensor input) {
        if (input.rank() != 2) {
            throw new IllegalArgumentException(
                    "Transformer block input must be 2D"
            );
        }

        if (input.shape(1) != attentionNorm.getGamma().shape(0)) {
            throw new IllegalArgumentException(
                    "Input size does not match embedding size"
            );
        }
    }
}
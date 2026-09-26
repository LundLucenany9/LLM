package de.lundlucenany9.llm;

public class LanguageModel {
    private final Embedding embedding;
    private final PositionalEncoding positionalEncoding;
    private final TransformerBlock[] transformerBlocks;
    private final LanguageModelHead languageModelHead;
    private final int vocabularySize;
    private final int maxSequenceLength;
    private Tensor[] accumulatedParameterGradients;

    public LanguageModel(
            int vocabularySize,
            int embeddingSize,
            int numHeads,
            int hiddenSize,
            int numLayers,
            int maxSequenceLength
    ) {
        if (vocabularySize <= 0) {
            throw new IllegalArgumentException("Vocabulary size must be greater than zero");
        }
        if (embeddingSize <= 0) {
            throw new IllegalArgumentException("Embedding size must be greater than zero");
        }
        if (numHeads <= 0) {
            throw new IllegalArgumentException("Number of heads must be greater than zero");
        }
        if (hiddenSize <= 0) {
            throw new IllegalArgumentException("Hidden size must be greater than zero");
        }
        if (numLayers <= 0) {
            throw new IllegalArgumentException("Number of layers must be greater than zero");
        }
        if (maxSequenceLength <= 0) {
            throw new IllegalArgumentException("Maximum sequence length must be greater than zero");
        }
        if (embeddingSize % numHeads != 0) {
            throw new IllegalArgumentException(
                    "Embedding size must be divisible by number of heads"
            );
        }

        this.vocabularySize = vocabularySize;
        this.maxSequenceLength = maxSequenceLength;

        this.embedding = new Embedding(vocabularySize, embeddingSize);
        this.positionalEncoding = new PositionalEncoding(embeddingSize, maxSequenceLength);

        this.transformerBlocks = new TransformerBlock[numLayers];
        for (int i = 0; i < numLayers; i++) {
            transformerBlocks[i] = new TransformerBlock(
                    embeddingSize,
                    numHeads,
                    hiddenSize
            );
        }

        this.languageModelHead = new LanguageModelHead(
                embeddingSize,
                vocabularySize
        );
    }

    public Tensor forward(int[] tokenIds) {
        validateTokenIds(tokenIds);

        Tensor hidden = embedding.forward(tokenIds);
        hidden = positionalEncoding.forward(hidden);

        for (TransformerBlock transformerBlock : transformerBlocks) {
            hidden = transformerBlock.forward(hidden);
        }

        return languageModelHead.forward(hidden);
    }

    public Tensor backward(int[] tokenIds, Tensor outputGradient) {
        validateTokenIds(tokenIds);

        if (outputGradient.rank() != 2
                || outputGradient.shape(0) != tokenIds.length
                || outputGradient.shape(1) != vocabularySize) {
            throw new IllegalArgumentException(
                    "Output gradient has incorrect shape"
            );
        }

        Tensor hidden = embedding.forward(tokenIds);
        hidden = positionalEncoding.forward(hidden);

        Tensor[] blockInputs = new Tensor[transformerBlocks.length];

        for (int i = 0; i < transformerBlocks.length; i++) {
            blockInputs[i] = hidden;
            hidden = transformerBlocks[i].forward(hidden);
        }

        Tensor gradient = languageModelHead.backward(
                hidden,
                outputGradient
        );

        for (int i = transformerBlocks.length - 1; i >= 0; i--) {
            gradient = transformerBlocks[i].backward(
                    blockInputs[i],
                    gradient
            );
        }

        gradient = positionalEncoding.backward(gradient);

        Tensor embeddingGradient = embedding.backward(tokenIds, gradient);
        accumulateParameterGradients();

        return embeddingGradient;
    }

    private void validateTokenIds(int[] tokenIds) {
        if (tokenIds == null || tokenIds.length == 0) {
            throw new IllegalArgumentException(
                    "Token IDs must not be empty"
            );
        }

        if (tokenIds.length > maxSequenceLength) {
            throw new IllegalArgumentException(
                    "Sequence is longer than the maximum sequence length"
            );
        }

        for (int tokenId : tokenIds) {
            if (tokenId < 0 || tokenId >= vocabularySize) {
                throw new IllegalArgumentException(
                        "Token ID is outside the vocabulary"
                );
            }
        }
    }

    public int getMaxSequenceLength() {
        return maxSequenceLength;
    }

    public Embedding getEmbedding() {
        return embedding;
    }

    PositionalEncoding getPositionalEncoding() {
        return positionalEncoding;
    }

    TransformerBlock[] getTransformerBlocks() {
        return transformerBlocks;
    }

    LanguageModelHead getLanguageModelHead() {
        return languageModelHead;
    }

    public int getVocabularySize() {
        return vocabularySize;
    }

    public Tensor[] getParameters() {
        int total = 1 + languageModelHead.getParameters().length;

        Tensor[][] blockParameters = new Tensor[transformerBlocks.length][];
        for (int i = 0; i < transformerBlocks.length; i++) {
            blockParameters[i] = transformerBlocks[i].getParameters();
            total += blockParameters[i].length;
        }

        Tensor[] parameters = new Tensor[total];
        int index = 0;

        parameters[index++] = embedding.getWeights();

        for (Tensor[] block : blockParameters) {
            for (Tensor parameter : block) {
                parameters[index++] = parameter;
            }
        }

        for (Tensor parameter : languageModelHead.getParameters()) {
            parameters[index++] = parameter;
        }

        return parameters;
    }

    public Tensor[] getParameterGradients() {
        if (accumulatedParameterGradients == null) {
            throw new IllegalStateException("No parameter gradients have been calculated yet");
        }

        return accumulatedParameterGradients;
    }

    public void zeroGradients() {
        if (accumulatedParameterGradients == null) {
            return;
        }

        for (Tensor gradient : accumulatedParameterGradients) {
            gradient.fill(0.0f);
        }
    }

    private void accumulateParameterGradients() {
        Tensor[] currentGradients = getCurrentParameterGradients();

        if (accumulatedParameterGradients == null) {
            accumulatedParameterGradients = new Tensor[currentGradients.length];

            for (int i = 0; i < currentGradients.length; i++) {
                accumulatedParameterGradients[i] = copyTensor(currentGradients[i]);
            }

            return;
        }

        for (int i = 0; i < currentGradients.length; i++) {
            Tensor accumulated = accumulatedParameterGradients[i];
            Tensor current = currentGradients[i];

            for (int j = 0; j < accumulated.size(); j++) {
                accumulated.setFlat(
                        accumulated.getFlat(j) + current.getFlat(j),
                        j
                );
            }
        }
    }

    private Tensor[] getCurrentParameterGradients() {
        int total = 1 + languageModelHead.getParameterGradients().length;

        Tensor[][] blockGradients = new Tensor[transformerBlocks.length][];
        for (int i = 0; i < transformerBlocks.length; i++) {
            blockGradients[i] = transformerBlocks[i].getParameterGradients();
            total += blockGradients[i].length;
        }

        Tensor[] gradients = new Tensor[total];
        int index = 0;

        gradients[index++] = embedding.getWeightGradient();

        for (Tensor[] block : blockGradients) {
            for (Tensor gradient : block) {
                gradients[index++] = gradient;
            }
        }

        for (Tensor gradient : languageModelHead.getParameterGradients()) {
            gradients[index++] = gradient;
        }

        return gradients;
    }

    private Tensor copyTensor(Tensor source) {
        Tensor copy = new Tensor(source.shape());

        for (int i = 0; i < source.size(); i++) {
            copy.setFlat(source.getFlat(i), i);
        }

        return copy;
    }
}

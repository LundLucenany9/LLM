package de.lundlucenany9.llm;

import java.util.Arrays;

public final class CudaGenerator {
    private final CudaLanguageModel model;
    private final Tokenizer tokenizer;

    public CudaGenerator(CudaLanguageModel model, Tokenizer tokenizer) {
        if (model == null || tokenizer == null) {
            throw new IllegalArgumentException("Model and tokenizer must not be null");
        }
        this.model = model;
        this.tokenizer = tokenizer;
    }

    public String generate(String prompt, int maxNewTokens) {
        return generate(prompt, maxNewTokens, SamplingConfig.greedy());
    }

    public String generate(String prompt, int maxNewTokens, SamplingConfig config) {
        if (prompt == null || maxNewTokens < 0 || config == null) {
            throw new IllegalArgumentException("Invalid generation arguments");
        }

        int[] promptTokens = tokenizer.encode(prompt);
        if (promptTokens.length == 0) {
            if (maxNewTokens == 0) {
                return "";
            }
            throw new IllegalArgumentException("Prompt must contain at least one token");
        }

        if (promptTokens.length + maxNewTokens > model.getMaxSequenceLength()) {
            throw new IllegalArgumentException(
                    "Generated sequence would exceed the maximum sequence length"
            );
        }

        if (maxNewTokens == 0) {
            return tokenizer.decode(promptTokens);
        }

        int[] initialTokens = Arrays.copyOf(promptTokens, promptTokens.length + maxNewTokens);
        int length = promptTokens.length;
        CudaTensor logits = CudaTensor.allocate(1, model.getVocabularySize());
        CudaTensor samplingWeights = CudaTensor.allocate(model.getVocabularySize());
        CudaIntBuffer tokens = CudaIntBuffer.from(initialTokens);
        CudaIntBuffer samplingWorkspace = new CudaIntBuffer(model.getVocabularySize());

        model.startGenerationCache();
        CudaKernels.beginAsynchronousExecution();
        try {
            for (int position = 0; position < promptTokens.length; position++) {
                model.forwardNextTokenDeviceInto(
                        tokens.pointerAt(position),
                        position,
                        logits
                );
            }

            for (int generated = 0; generated < maxNewTokens; generated++) {
                if (config.topK() == 1) {
                    CudaKernels.argmaxToDevice(
                            logits.rawDevicePointer(),
                            tokens.pointerAt(length),
                            1,
                            logits.shape(1)
                    );
                } else {
                    CudaKernels.sampleLogits(
                            logits.rawDevicePointer(),
                            samplingWeights.rawDevicePointer(),
                            samplingWorkspace.pointer(),
                            tokens.pointerAt(length),
                            model.getVocabularySize(),
                            config.temperature(),
                            config.topK(),
                            config.topP(),
                            config.seed(),
                            generated
                    );
                }

                length++;

                if (generated + 1 < maxNewTokens) {
                    model.forwardNextTokenDeviceInto(
                            tokens.pointerAt(length - 1),
                            length - 1,
                            logits
                    );
                }
            }

            return tokenizer.decode(Arrays.copyOf(tokens.toArray(), length));
        } finally {
            CudaKernels.endAsynchronousExecution();
            samplingWorkspace.close();
            samplingWeights.close();
            logits.close();
            model.clearGenerationCache();
            tokens.close();
        }
    }
}

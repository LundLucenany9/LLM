package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class CudaBpeLanguageModelIntegrationTest {

    @Test
    void bpeTokenizerAndCudaLanguageModelRunEndToEnd() throws Exception {
        String corpus = Files.readString(
                Path.of("src/test/resources/bpe-benchmark-corpus.txt"),
                StandardCharsets.UTF_8
        );

        BpeVocabulary vocabulary = new BpeTrainer().train(List.of(corpus), 300);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        String text = "<bos><user>Goethe</user><assistant>Hallo</assistant><eos>";
        int[] tokens = tokenizer.encode(text);

        assertTrue(tokens.length > 0);
        assertEquals(text, tokenizer.decode(tokens));

        int sequenceLength = Math.min(tokens.length - 1, 8);
        assertTrue(sequenceLength >= 2);

        int[] input = java.util.Arrays.copyOf(tokens, sequenceLength);
        int[] target = java.util.Arrays.copyOfRange(tokens, 1, sequenceLength + 1);

        long baselineDeviceBytes = CudaTensor.activeDeviceBytes();
        System.out.println(
                "[CUDA-BPE] baseline device memory = "
                        + baselineDeviceBytes + " bytes"
        );

        try (CudaLanguageModel model = new CudaLanguageModel(
                tokenizer.vocabularySize(),
                8,
                2,
                16,
                1,
                32
        );
             CudaAdam optimizer = new CudaAdam(0.001f)) {

            try (CudaTensor logits = model.forward(input)) {
                assertEquals(sequenceLength, logits.shape(0));
                assertEquals(tokenizer.vocabularySize(), logits.shape(1));

                try (CudaCrossEntropyLoss.Result loss =
                             CudaCrossEntropyLoss.forwardAndBackward(logits, target)) {
                    assertTrue(Float.isFinite(loss.loss()));
                    assertEquals(logits.shape(0), loss.gradient().shape(0));
                    assertEquals(logits.shape(1), loss.gradient().shape(1));

                    try (CudaTensor inputGradient = model.backward(input, loss.gradient())) {
                        assertArrayEquals(inputShape(input), inputGradient.shape());
                        assertFinite(inputGradient);
                    }
                }
            }

            System.out.println("[CUDA-BPE] Starting focused training run");

            String trainingText =
                    "<bos><user>Goethe</user><assistant>Hallo Goethe. "
                            + "Goethe war ein deutscher Dichter.</assistant><eos>";
            int[] trainingTokens = tokenizer.encode(trainingText);
            assertTrue(trainingTokens.length > 8);

            int trainingLength = Math.min(trainingTokens.length - 1, 32);
            int[] trainingInput = java.util.Arrays.copyOf(trainingTokens, trainingLength);
            int[] trainingTarget = java.util.Arrays.copyOfRange(
                    trainingTokens, 1, trainingLength + 1);

            float firstLoss = Float.NaN;
            float lastLoss = Float.NaN;
            for (int step = 0; step < 500; step++) {
                model.zeroGradients();

                try (CudaTensor logits = model.forward(trainingInput);
                     CudaCrossEntropyLoss.Result loss =
                             CudaCrossEntropyLoss.forwardAndBackward(logits, trainingTarget)) {
                    if (step == 0) {
                        firstLoss = loss.loss();
                    }
                    lastLoss = loss.loss();

                    if (step % 50 == 0 || step == 499) {
                        System.out.printf(
                                "[CUDA-BPE] step=%d loss=%.6f%n",
                                step,
                                loss.loss()
                        );
                    }

                    assertTrue(Float.isFinite(loss.loss()));
                    model.backward(trainingInput, loss.gradient()).close();
                }

                CudaTensor[] gradients = model.getParameterGradients();
                for (CudaTensor gradient : gradients) {
                    assertFinite(gradient);
                }
                optimizer.step(model.getParameters(), gradients);
            }

            System.out.printf(
                    "[CUDA-BPE] training complete: firstLoss=%.6f lastLoss=%.6f%n",
                    firstLoss,
                    lastLoss
            );
            assertTrue(lastLoss < firstLoss,
                    "Expected focused training loss to decrease");

            CudaGenerator generator = new CudaGenerator(model, tokenizer);
            String prompt = "<bos><user>Goethe</user><assistant>";

            String generated = generator.generate(prompt, 8);
            long afterFirstGeneration = CudaTensor.activeDeviceBytes();

            String generatedAgain = generator.generate(prompt, 8);
            long afterSecondGeneration = CudaTensor.activeDeviceBytes();

            System.out.println(
                    "[CUDA-BPE] device memory after first generation  = "
                            + afterFirstGeneration + " bytes"
            );
            System.out.println(
                    "[CUDA-BPE] device memory after second generation = "
                            + afterSecondGeneration + " bytes"
            );
            System.out.println("[CUDA-BPE] prompt     = " + prompt);
            System.out.println("[CUDA-BPE] generated  = " + generated);
            System.out.println("[CUDA-BPE] generated2 = " + generatedAgain);

            assertNotNull(generated);
            assertTrue(generated.startsWith(prompt));
            assertNotNull(generatedAgain);
            assertTrue(generatedAgain.startsWith(prompt));
            assertEquals(
                    afterFirstGeneration,
                    afterSecondGeneration,
                    "Repeated generation leaked CUDA device memory"
            );
        }

        long afterCloseDeviceBytes = CudaTensor.activeDeviceBytes();
        System.out.println(
                "[CUDA-BPE] device memory after model/optimizer close = "
                        + afterCloseDeviceBytes + " bytes"
        );
        assertEquals(
                0L,
                afterCloseDeviceBytes,
                "End-to-end generation left active CUDA tensor device memory"
        );
        assertEquals(
                baselineDeviceBytes,
                afterCloseDeviceBytes,
                "End-to-end test leaked CUDA device memory"
        );
    }

    private static int[] inputShape(int[] input) {
        return new int[]{300, 8};
    }

    private static void assertFinite(CudaTensor tensor) {
        Tensor cpu = tensor.toTensor();
        for (int i = 0; i < cpu.size(); i++) {
            assertTrue(Float.isFinite(cpu.getFlat(i)),
                    "Expected finite CUDA value but got " + cpu.getFlat(i));
        }
    }
}

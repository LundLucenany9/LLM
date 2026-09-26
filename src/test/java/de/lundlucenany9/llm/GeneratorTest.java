package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GeneratorTest {

    @Test
    void generatingZeroTokensReturnsPromptUnchanged() {
        Tokenizer tokenizer = new CharacterTokenizer();
        LanguageModel model = new LanguageModel(
                tokenizer.vocabularySize(),
                8,
                2,
                16,
                1,
                16
        );

        Generator generator = new Generator(model, tokenizer);

        assertEquals("hello", generator.generate("hello", 0));
    }

    @Test
    void generationAppendsRequestedNumberOfTokens() {
        Tokenizer tokenizer = new CharacterTokenizer();
        LanguageModel model = new LanguageModel(
                tokenizer.vocabularySize(),
                8,
                2,
                16,
                1,
                16
        );

        Generator generator = new Generator(model, tokenizer);

        String result = generator.generate("hello", 3);

        System.out.println("result = " + result);
        assertEquals(8, result.length());
        assertTrue(result.startsWith("hello"));
    }

    @Test
    void generationUsesGreedyArgmax() {
        Tokenizer tokenizer = new CharacterTokenizer();
        LanguageModel model = new LanguageModel(
                tokenizer.vocabularySize(),
                8,
                2,
                16,
                1,
                16
        );

        String prompt = "hello";
        int[] promptTokens = tokenizer.encode(prompt);
        Tensor logits = model.forward(promptTokens);

        int expectedToken = argmax(logits, promptTokens.length - 1);
        String expected = prompt + tokenizer.decode(new int[]{expectedToken});

        Generator generator = new Generator(model, tokenizer);

        assertEquals(expected, generator.generate(prompt, 1));
    }

    private static int argmax(Tensor logits, int row) {
        int vocabularySize = logits.shape(1);
        int bestToken = 1;
        float bestValue = logits.get(row, 1);

        for (int token = 2; token < vocabularySize; token++) {
            float value = logits.get(row, token);
            if (value > bestValue) {
                bestValue = value;
                bestToken = token;
            }
        }

        return bestToken;
    }

    @Test
    void generationRejectsSequenceLongerThanModelMaximum() {
        Tokenizer tokenizer = new CharacterTokenizer();
        LanguageModel model = new LanguageModel(
                tokenizer.vocabularySize(),
                8,
                2,
                16,
                1,
                6
        );

        Generator generator = new Generator(model, tokenizer);

        assertThrows(
                IllegalArgumentException.class,
                () -> generator.generate("hello", 2)
        );
    }
}

package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class GeneratorGreedyTest {

    @Test
    void generationChoosesTokenWithHighestLogit() {
        Tokenizer tokenizer = new CharacterTokenizer();
        LanguageModel model = new LanguageModel(
                tokenizer.vocabularySize(),
                8,
                2,
                16,
                1,
                4
        );

        Tensor[] parameters = model.getParameters();
        Tensor weights = parameters[parameters.length - 2];
        Tensor bias = parameters[parameters.length - 1];

        weights.fill(0.0f);
        bias.fill(0.0f);

        int expectedToken = tokenizer.encode("x")[0];
        bias.set(10.0f, expectedToken);

        Generator generator = new Generator(model, tokenizer);

        assertEquals("ax", generator.generate("a", 1));
    }
}

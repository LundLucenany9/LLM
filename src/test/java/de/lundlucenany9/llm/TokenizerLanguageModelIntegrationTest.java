package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

class TokenizerLanguageModelIntegrationTest {

    @Test
    void tokenizedTextCanBeTrainedByLanguageModel() {
        Tokenizer tokenizer = new CharacterTokenizer();
        int[] tokens = tokenizer.encode("hello world!");

        DataLoader dataLoader = new DataLoader(
                tokens,
                4,
                1,
                false
        );

        LanguageModel model = new LanguageModel(
                tokenizer.vocabularySize(),
                8,
                2,
                16,
                1,
                4
        );

        Tensor[] parameters = model.getParameters();
        Tensor[] before = new Tensor[parameters.length];

        for (int i = 0; i < parameters.length; i++) {
            before[i] = new Tensor(parameters[i].shape());

            for (int j = 0; j < parameters[i].size(); j++) {
                before[i].setFlat(parameters[i].getFlat(j), j);
            }
        }

        Trainer trainer = new Trainer(
                model,
                dataLoader,
                new SGD(0.01f)
        );

        trainer.trainEpoch();

        boolean changed = false;

        for (int i = 0; i < parameters.length && !changed; i++) {
            for (int j = 0; j < parameters[i].size(); j++) {
                if (parameters[i].getFlat(j) != before[i].getFlat(j)) {
                    changed = true;
                    break;
                }
            }
        }

        assertTrue(changed);
    }
}

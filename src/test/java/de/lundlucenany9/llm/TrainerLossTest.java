package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

class TrainerLossTest {

    @Test
    void trainEpochReturnsAverageLoss() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 1, 16
        );

        DataLoader dataLoader = new DataLoader(
                new int[]{0, 1, 2, 3, 4, 5},
                2,
                1,
                false
        );

        Trainer trainer = new Trainer(
                model,
                dataLoader,
                new SGD(0.01f)
        );

        float loss = trainer.trainEpoch();

        assertTrue(Float.isFinite(loss));
        assertTrue(loss > 0.0f);
    }
}

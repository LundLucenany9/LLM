package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

class TrainingConvergenceTest {

    @Test
    void trainingReducesLoss() {
        LanguageModel model = new LanguageModel(
                5,
                8,
                2,
                16,
                1,
                4
        );

        DataLoader dataLoader = new DataLoader(
                new int[]{2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4},
                4,
                1,
                false
        );

        Trainer trainer = new Trainer(
                model,
                dataLoader,
                new Adam(0.01f)
        );

        float initialLoss = trainer.trainEpoch();
        float finalLoss = initialLoss;

        for (int epoch = 0; epoch < 50; epoch++) {
            finalLoss = trainer.trainEpoch();
        }
        System.out.println("initialLoss = " + initialLoss);
        System.out.println("finalLoss = " + finalLoss);
        assertTrue(finalLoss < initialLoss);
    }
}

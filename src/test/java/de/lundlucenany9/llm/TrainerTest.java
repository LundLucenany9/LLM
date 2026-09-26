package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

class TrainerTest {

    private static class RecordingOptimizer implements Optimizer {
        private Tensor[] gradients;
        private int stepCount;

        @Override
        public void step(Tensor[] parameters, Tensor[] gradients) {
            stepCount++;
            this.gradients = new Tensor[gradients.length];
            for (int i = 0; i < gradients.length; i++) {
                this.gradients[i] = new Tensor(gradients[i].shape());
                for (int j = 0; j < gradients[i].size(); j++) {
                    this.gradients[i].setFlat(gradients[i].getFlat(j), j);
                }
            }
        }
    }

    @Test
    void averagesGradientsAcrossBatch() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 1, 16
        );

        int[] firstInput = {0, 1};
        int[] firstTarget = {1, 2};
        int[] secondInput = {2, 3};
        int[] secondTarget = {3, 4};

        model.zeroGradients();
        model.backward(
                firstInput,
                CrossEntropyLoss.backward(
                        model.forward(firstInput),
                        firstTarget
                )
        );
        model.backward(
                secondInput,
                CrossEntropyLoss.backward(
                        model.forward(secondInput),
                        secondTarget
                )
        );

        Tensor[] summedGradients = model.getParameterGradients();
        Tensor[] expected = new Tensor[summedGradients.length];

        for (int i = 0; i < summedGradients.length; i++) {
            expected[i] = new Tensor(summedGradients[i].shape());
            for (int j = 0; j < summedGradients[i].size(); j++) {
                expected[i].setFlat(
                        summedGradients[i].getFlat(j) / 2.0f,
                        j
                );
            }
        }

        model.zeroGradients();

        DataLoader dataLoader = new DataLoader(
                new int[]{0, 1, 2, 3, 4},
                2,
                2,
                false
        );

        RecordingOptimizer optimizer = new RecordingOptimizer();
        Trainer trainer = new Trainer(model, dataLoader, optimizer);

        trainer.trainEpoch();

        for (int i = 0; i < expected.length; i++) {
            for (int j = 0; j < expected[i].size(); j++) {
                assertEquals(
                        expected[i].getFlat(j),
                        optimizer.gradients[i].getFlat(j),
                        1e-5f
                );
            }
        }
    }

    @Test
    void trainEpochCanBeCalledMultipleTimes() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 1, 16
        );

        DataLoader dataLoader = new DataLoader(
                new int[]{0, 1, 2, 3, 4},
                2,
                2,
                false
        );

        RecordingOptimizer optimizer = new RecordingOptimizer();
        Trainer trainer = new Trainer(model, dataLoader, optimizer);

        trainer.trainEpoch();
        assertEquals(1, optimizer.stepCount);

        trainer.trainEpoch();
        assertEquals(2, optimizer.stepCount);
    }

    @Test
    void trainerCanUseAdam() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 1, 16
        );

        DataLoader dataLoader = new DataLoader(
                new int[]{0, 1, 2, 3, 4, 5},
                2,
                1,
                false
        );

        Tensor[] parameters = model.getParameters();
        float before = parameters[0].getFlat(0);

        Trainer trainer = new Trainer(
                model,
                dataLoader,
                new Adam(0.001f)
        );

        trainer.trainEpoch();

        float after = parameters[0].getFlat(0);

        assertNotEquals(before, after);
    }

    @Test
    void trainingStepUpdatesParameters() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 1, 16
        );

        DataLoader dataLoader = new DataLoader(
                new int[]{0, 1, 2, 3, 4, 5},
                2,
                1,
                false
        );

        Tensor[] parameters = model.getParameters();
        float before = parameters[0].getFlat(0);

        Trainer trainer = new Trainer(
                model,
                dataLoader,
                new SGD(0.01f)
        );

        trainer.trainEpoch();

        float after = parameters[0].getFlat(0);

        assertNotEquals(before, after);
    }
}

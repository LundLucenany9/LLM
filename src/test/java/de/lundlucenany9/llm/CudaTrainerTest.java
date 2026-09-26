package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class CudaTrainerTest {

    @Test
    void validatesConstructorArguments() {
        LanguageModel model = new LanguageModel(8, 4, 2, 6, 1, 8);
        try (CudaLanguageModel gpu = new CudaLanguageModel(model)) {
            DataLoader loader = new DataLoader(new int[]{0, 1, 2, 3, 4}, 2, 1, false);
            CudaSGD optimizer = new CudaSGD(0.1f);

            assertThrows(IllegalArgumentException.class,
                    () -> new CudaTrainer(null, loader, optimizer));
            assertThrows(IllegalArgumentException.class,
                    () -> new CudaTrainer(gpu, null, optimizer));
            assertThrows(IllegalArgumentException.class,
                    () -> new CudaTrainer(gpu, loader, null));
            assertThrows(IllegalArgumentException.class,
                    () -> new CudaTrainer(gpu, loader, new SGD(0.1f)));
        }
    }

    @Test
    void trainEpochWithAdamRunsMultipleSteps() {
        LanguageModel source = new LanguageModel(8, 4, 2, 6, 1, 8);
        try (CudaLanguageModel gpu = new CudaLanguageModel(source)) {
            DataLoader loader = new DataLoader(new int[]{0, 1, 2, 3, 4, 5}, 3, 1, false);
            try (CudaTrainer trainer = new CudaTrainer(gpu, loader, new CudaAdam(0.001f))) {
                float firstLoss = trainer.trainEpoch();
                float secondLoss = trainer.trainEpoch();

                assertTrue(Float.isFinite(firstLoss));
                assertTrue(Float.isFinite(secondLoss));
                assertNotEquals(firstLoss, secondLoss, 1e-7f,
                        "Multiple Adam training epochs should not produce an identical loss");
            }
        }
    }

    @Test
    void repeatedTrainingDoesNotAccumulateCudaTensorMemory() {
        long baseline = CudaTensor.activeDeviceBytes();
        LanguageModel source = new LanguageModel(8, 4, 2, 6, 1, 8);
        try (CudaLanguageModel gpu = new CudaLanguageModel(source);
             CudaTrainer trainer = new CudaTrainer(
                     gpu,
                     new DataLoader(new int[]{0, 1, 2, 3, 4, 5}, 3, 1, false),
                     new CudaAdam(0.001f))) {

            assertTrue(Float.isFinite(trainer.trainEpoch()));
            long before = CudaTensor.activeDeviceBytes();

            for (int epoch = 1; epoch < 10; epoch++) {
                assertTrue(Float.isFinite(trainer.trainEpoch()));
                long current = CudaTensor.activeDeviceBytes();
                assertEquals(before, current,
                        "CudaTensor memory grew after epoch " + (epoch + 1)
                                + ": before=" + before + ", current=" + current);
            }
        }

        assertEquals(baseline, CudaTensor.activeDeviceBytes(),
                "Closing the model and trainer must release all CudaTensor allocations");
    }

    @Test
    void trainEpochUpdatesParameters() {
        LanguageModel source = new LanguageModel(8, 4, 2, 6, 1, 8);
        try (CudaLanguageModel gpu = new CudaLanguageModel(source)) {
            DataLoader loader = new DataLoader(new int[]{0, 1, 2, 3, 4, 5}, 3, 1, false);
            try (CudaTrainer trainer = new CudaTrainer(gpu, loader, new CudaSGD(0.01f))) {

            CudaTensor[] parameters = gpu.getParameters();
            float[] before = new float[parameters.length];
            for (int i = 0; i < parameters.length; i++) {
                before[i] = parameters[i].toTensor().sum();
            }

            float loss = trainer.trainEpoch();

            assertTrue(Float.isFinite(loss));
            boolean changed = false;
            for (int i = 0; i < parameters.length; i++) {
                float after = parameters[i].toTensor().sum();
                if (Math.abs(after - before[i]) > 1e-7f) {
                    changed = true;
                    break;
                }
            }
            assertTrue(changed, "Training must update at least one parameter");
            }
        }
    }
}

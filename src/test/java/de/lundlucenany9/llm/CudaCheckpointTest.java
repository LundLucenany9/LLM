package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class CudaCheckpointTest {

    @Test
    void roundTripRestoresParametersAndAdamState() throws Exception {
        long baseline = CudaTensor.activeDeviceBytes();
        Path checkpoint = Files.createTempFile("llm-checkpoint-", ".bin");

        try {
            CudaLanguageModel firstModel = new CudaLanguageModel(16, 8, 2, 16, 1, 16);
            CudaAdam firstOptimizer = new CudaAdam(0.001f, 0.9f, 0.999f, 1e-8f);

            try (firstModel; firstOptimizer) {
                CudaTensor[] firstParameters = firstModel.getParameters();
                CudaTensor[] initialGradients = onesLike(firstParameters);
                try {
                    firstOptimizer.step(firstParameters, initialGradients);
                } finally {
                    closeAll(initialGradients);
                }

                assertEquals(1, firstOptimizer.getStep());

                CudaCheckpoint.save(checkpoint, firstModel, firstOptimizer);

                CudaLanguageModel restoredModel = new CudaLanguageModel(16, 8, 2, 16, 1, 16);
                CudaAdam restoredOptimizer = new CudaAdam(0.001f, 0.9f, 0.999f, 1e-8f);

                try (restoredModel; restoredOptimizer) {
                    CudaCheckpoint.load(checkpoint, restoredModel, restoredOptimizer);

                    assertEquals(1, restoredOptimizer.getStep());
                    assertParametersEqual(firstParameters, restoredModel.getParameters());

                    CudaTensor[] firstGradients = onesLike(firstParameters);
                    CudaTensor[] restoredGradients = onesLike(restoredModel.getParameters());
                    try {
                        firstOptimizer.step(firstParameters, firstGradients);
                        restoredOptimizer.step(restoredModel.getParameters(), restoredGradients);
                    } finally {
                        closeAll(firstGradients);
                        closeAll(restoredGradients);
                    }

                    assertEquals(2, firstOptimizer.getStep());
                    assertEquals(2, restoredOptimizer.getStep());
                    assertParametersEqual(firstParameters, restoredModel.getParameters());
                }
            }
        } finally {
            Files.deleteIfExists(checkpoint);
        }

        assertEquals(baseline, CudaTensor.activeDeviceBytes());
    }

    @Test
    void rejectsDifferentModelConfiguration() throws Exception {
        Path checkpoint = Files.createTempFile("llm-checkpoint-", ".bin");
        try {
            try (CudaLanguageModel source = new CudaLanguageModel(16, 8, 2, 16, 1, 16);
                 CudaAdam optimizer = new CudaAdam(0.001f)) {
                CudaTensor[] gradients = onesLike(source.getParameters());
                try {
                    optimizer.step(source.getParameters(), gradients);
                } finally {
                    closeAll(gradients);
                }
                CudaCheckpoint.save(checkpoint, source, optimizer);
            }

            try (CudaLanguageModel wrongModel = new CudaLanguageModel(17, 8, 2, 16, 1, 16);
                 CudaAdam optimizer = new CudaAdam(0.001f)) {
                assertThrows(
                        java.io.IOException.class,
                        () -> CudaCheckpoint.load(checkpoint, wrongModel, optimizer)
                );
            }
        } finally {
            Files.deleteIfExists(checkpoint);
        }
    }

    private static CudaTensor[] onesLike(CudaTensor[] tensors) {
        CudaTensor[] result = new CudaTensor[tensors.length];
        for (int i = 0; i < tensors.length; i++) {
            Tensor ones = new Tensor(tensors[i].shape());
            for (int j = 0; j < ones.size(); j++) {
                ones.setFlat(1.0f, j);
            }
            result[i] = new CudaTensor(ones);
        }
        return result;
    }

    private static void closeAll(CudaTensor[] tensors) {
        for (CudaTensor tensor : tensors) {
            if (tensor != null) tensor.close();
        }
    }

    private static void assertParametersEqual(CudaTensor[] expected, CudaTensor[] actual) {
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertArrayEquals(
                    flat(expected[i]),
                    flat(actual[i]),
                    1e-6f,
                    "Parameter " + i + " differs"
            );
        }
    }

    private static float[] flat(CudaTensor tensor) {
        Tensor cpu = tensor.toTensor();
        float[] result = new float[cpu.size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = cpu.getFlat(i);
        }
        return result;
    }
}

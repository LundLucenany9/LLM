package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CudaEmbeddingTest {

    @Test
    void computesEmbeddingLookupOnGpu() {
        Embedding embedding = new Embedding(4, 3);
        embedding.getWeights().set(1, 0, 0);
        embedding.getWeights().set(2, 0, 1);
        embedding.getWeights().set(3, 0, 2);
        embedding.getWeights().set(4, 1, 0);
        embedding.getWeights().set(5, 1, 1);
        embedding.getWeights().set(6, 1, 2);
        embedding.getWeights().set(7, 2, 0);
        embedding.getWeights().set(8, 2, 1);
        embedding.getWeights().set(9, 2, 2);

        try (CudaEmbedding cudaEmbedding = new CudaEmbedding(embedding);
             CudaTensor output = cudaEmbedding.forward(new int[]{2, 0, 1})) {
            assertArrayEquals(new float[]{
                    7, 8, 9,
                    1, 2, 3,
                    4, 5, 6
            }, values(output), 1e-5f);
        }
    }

    @Test
    void accumulatesRepeatedTokenGradients() {
        Embedding embedding = new Embedding(3, 2);

        try (CudaEmbedding cudaEmbedding = new CudaEmbedding(embedding);
             CudaTensor gradient = new CudaTensor(matrix(3, 2, 1, 2, 3, 4, 5, 6))) {
            cudaEmbedding.backward(new int[]{1, 1, 2}, gradient);

            assertArrayEquals(new float[]{0, 0, 4, 6, 5, 6},
                    values(cudaEmbedding.getWeightGradient()), 1e-5f);
        }
    }

    @Test
    void rejectsInvalidTokenId() {
        Embedding embedding = new Embedding(3, 2);
        try (CudaEmbedding cudaEmbedding = new CudaEmbedding(embedding)) {
            assertThrows(IllegalArgumentException.class,
                    () -> cudaEmbedding.forward(new int[]{0, 3}));
        }
    }

    private static Tensor matrix(int rows, int columns, float... values) {
        Tensor tensor = new Tensor(rows, columns);
        for (int i = 0; i < values.length; i++) {
            tensor.setFlat(values[i], i);
        }
        return tensor;
    }

    private static float[] values(CudaTensor tensor) {
        Tensor cpu = tensor.toTensor();
        float[] values = new float[cpu.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = cpu.getFlat(i);
        }
        return values;
    }
}

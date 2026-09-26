package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class CudaMultiHeadAttentionTest {

    @Test
    void forwardMatchesCpu() {
        MultiHeadAttention cpu = new MultiHeadAttention(4, 2);
        Tensor x = m(3, 4,
                1, 2, 3, 4,
                5, 6, 7, 8,
                2, 4, 6, 8);

        try (CudaMultiHeadAttention gpu = new CudaMultiHeadAttention(cpu);
             CudaTensor cx = new CudaTensor(x);
             CudaTensor y = gpu.forward(cx)) {
            assertArrayEquals(flat(cpu.forward(x)), flat(y), 1e-5f);
        }
    }

    @Test
    void backwardMatchesCpu() {
        MultiHeadAttention cpu = new MultiHeadAttention(4, 2);
        Tensor x = m(3, 4,
                1, 2, 3, 4,
                5, 6, 7, 8,
                2, 4, 6, 8);
        Tensor g = m(3, 4,
                1, -2, 3, -4,
                2, 1, -3, 4,
                -1, 0, 2, -2);

        Tensor expected = cpu.backward(x, g);
        Tensor[] expectedGradients = cpu.getParameterGradients();

        try (CudaMultiHeadAttention gpu = new CudaMultiHeadAttention(cpu);
             CudaTensor cx = new CudaTensor(x);
             CudaTensor cg = new CudaTensor(g);
             CudaTensor y = gpu.backward(cx, cg)) {

            assertArrayEquals(flat(expected), flat(y), 1e-4f);

            CudaTensor[] actualGradients = gpu.getParameterGradients();
            assertEquals(4, actualGradients.length);

            Tensor expectedQkvWeights = new Tensor(4, 12);
            Tensor expectedQkvBias = new Tensor(12);
            for (int head = 0; head < 2; head++) {
                int base = head * 6;
                int offset = head * 2;

                copyColumns(expectedGradients[base], expectedQkvWeights, offset);
                copyColumns(expectedGradients[base + 2], expectedQkvWeights, 4 + offset);
                copyColumns(expectedGradients[base + 4], expectedQkvWeights, 8 + offset);

                copyVector(expectedGradients[base + 1], expectedQkvBias, offset);
                copyVector(expectedGradients[base + 3], expectedQkvBias, 4 + offset);
                copyVector(expectedGradients[base + 5], expectedQkvBias, 8 + offset);
            }

            assertArrayEquals(flat(expectedQkvWeights), flat(actualGradients[0]), 5e-4f);
            assertArrayEquals(flat(expectedQkvBias), flat(actualGradients[1]), 5e-4f);
            assertArrayEquals(flat(expectedGradients[12]), flat(actualGradients[2]), 5e-4f);
            assertArrayEquals(flat(expectedGradients[13]), flat(actualGradients[3]), 5e-4f);
        }
    }

    @Test
    void causalMaskMatchesCpu() {
        try (CudaTensor mask = CudaMultiHeadAttention.createCausalMask(3)) {
            assertArrayEquals(flat(MultiHeadAttention.createCausalMask(3)), flat(mask), 0);
        }
    }

    private static void copyColumns(Tensor source, Tensor destination, int offset) {
        for (int row = 0; row < source.shape(0); row++) {
            for (int column = 0; column < source.shape(1); column++) {
                destination.set(source.get(row, column), row, offset + column);
            }
        }
    }

    private static void copyVector(Tensor source, Tensor destination, int offset) {
        for (int i = 0; i < source.shape(0); i++) {
            destination.set(source.get(i), offset + i);
        }
    }

    static Tensor m(int r, int c, float... v) {
        Tensor t = new Tensor(r, c);
        for (int i = 0; i < v.length; i++) t.setFlat(v[i], i);
        return t;
    }

    static float[] flat(Tensor t) {
        float[] a = new float[t.size()];
        for (int i = 0; i < a.length; i++) a[i] = t.getFlat(i);
        return a;
    }

    static float[] flat(CudaTensor t) {
        return flat(t.toTensor());
    }
}

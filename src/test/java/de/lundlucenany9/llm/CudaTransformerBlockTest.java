package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class CudaTransformerBlockTest {
    @Test
    void forwardMatchesCpu() {
        TransformerBlock cpu = new TransformerBlock(4, 2, 6);
        Tensor x = m(3, 4,
                1, 2, 3, 4,
                5, 6, 7, 8,
                2, 4, 6, 8);

        try (CudaTransformerBlock gpu = new CudaTransformerBlock(cpu);
             CudaTensor cx = new CudaTensor(x);
             CudaTensor y = gpu.forward(cx)) {
            assertArrayEquals(flat(cpu.forward(x)), flat(y), 1e-5f);
        }
    }

    @Test
    void backwardMatchesCpu() {
        TransformerBlock cpu = new TransformerBlock(4, 2, 6);
        Tensor x = m(3, 4,
                1, 2, 3, 4,
                5, 6, 7, 8,
                2, 4, 6, 8);
        Tensor g = m(3, 4,
                1, -2, 3, -4,
                2, 1, -3, 4,
                -1, 0, 2, -2);
        Tensor expected = cpu.backward(x, g);

        try (CudaTransformerBlock gpu = new CudaTransformerBlock(cpu);
             CudaTensor cx = new CudaTensor(x);
             CudaTensor cg = new CudaTensor(g);
             CudaTensor y = gpu.backward(cx, cg)) {
            assertArrayEquals(flat(expected), flat(y), 1e-5f);
        }
    }

    @Test
    void forwardWithCacheMatchesLegacyAtMultiplePositions() {
        TransformerBlock source = new TransformerBlock(4, 2, 6);

        try (CudaTransformerBlock legacy = new CudaTransformerBlock(source);
             CudaTransformerBlock optimized = new CudaTransformerBlock(source)) {

            legacy.startGenerationCache(8);
            optimized.startGenerationCache(8);

            for (int position = 0; position < 6; position++) {
                Tensor input = m(1, 4,
                        position + 1,
                        2 * position - 1,
                        0.5f * position,
                        4 - position);

                try (CudaTensor cxLegacy = new CudaTensor(input);
                     CudaTensor cxOptimized = new CudaTensor(input);
                     CudaTensor legacyOutput = legacy.forwardWithCacheLegacy(cxLegacy, position);
                     CudaTensor optimizedOutput = optimized.forwardWithCache(cxOptimized, position)) {

                    assertArrayEquals(
                            flat(legacyOutput),
                            flat(optimizedOutput),
                            1e-5f,
                            "Cached transformer output differs at position " + position
                    );
                }
            }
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

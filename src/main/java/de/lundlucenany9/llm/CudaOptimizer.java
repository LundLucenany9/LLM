package de.lundlucenany9.llm;

public interface CudaOptimizer extends AutoCloseable {
    void step(CudaTensor[] parameters, CudaTensor[] gradients);

    @Override
    default void close() {
    }
}

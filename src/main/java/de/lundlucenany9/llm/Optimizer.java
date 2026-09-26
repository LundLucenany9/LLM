package de.lundlucenany9.llm;

public interface Optimizer {

    void step(Tensor[] parameters, Tensor[] gradients);
}

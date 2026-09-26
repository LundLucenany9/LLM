package de.lundlucenany9.llm;

public interface Attention {
    Tensor forward(Tensor input);

    Tensor backward(Tensor input, Tensor outputGradient);
}
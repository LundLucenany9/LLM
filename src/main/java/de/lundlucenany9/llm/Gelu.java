package de.lundlucenany9.llm;

public final class Gelu {

    private Gelu() {
    }

    public static Tensor forward(Tensor input) {
        if (input.rank() != 1) {
            throw new IllegalArgumentException("GELU input must be 1D");
        }

        Tensor output = new Tensor(input.shape());

        for (int i = 0; i < input.shape(0); i++) {
            float x = input.get(i);

            float value = 0.5f * x * (
                    1.0f + (float) Math.tanh(
                            Math.sqrt(2.0 / Math.PI)
                                    * (x + 0.044715f * x * x * x)
                    )
            );

            output.set(value, i);
        }

        return output;
    }
    public static Tensor backward(Tensor input, Tensor outputGradient) {
        if (input.rank() != 1) {
            throw new IllegalArgumentException("GELU input must be 1D");
        }

        if (outputGradient.rank() != 1 || outputGradient.shape(0) != input.shape(0)) {
            throw new IllegalArgumentException("Output gradient has incorrect shape");
        }

        Tensor inputGradient = new Tensor(input.shape());
        float coefficient = (float) Math.sqrt(2.0 / Math.PI);

        for (int i = 0; i < input.shape(0); i++) {
            float x = input.get(i);

            float inner = coefficient * (x + 0.044715f * x * x * x);
            float tanh = (float) Math.tanh(inner);
            float derivativeInner = coefficient * (1.0f + 3.0f * 0.044715f * x * x);

            float derivative = 0.5f * (1.0f + tanh)
                    + 0.5f * x * (1.0f - tanh * tanh) * derivativeInner;

            inputGradient.set(outputGradient.get(i) * derivative, i);
        }

        return inputGradient;
    }
}
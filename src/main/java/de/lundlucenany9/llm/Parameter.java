package de.lundlucenany9.llm;

public class Parameter {

    private final Tensor value;
    private Tensor gradient;

    public Parameter(Tensor value) {
        if (value == null) {
            throw new IllegalArgumentException("Parameter value must not be null");
        }

        this.value = value;
    }

    public Tensor getValue() {
        return value;
    }

    public Tensor getGradient() {
        return gradient;
    }

    public void setGradient(Tensor gradient) {
        if (gradient == null) {
            throw new IllegalArgumentException("Gradient must not be null");
        }

        if (!value.hasSameShape(gradient)) {
            throw new IllegalArgumentException(
                    "Gradient shape must match parameter shape"
            );
        }

        this.gradient = gradient;
    }
}
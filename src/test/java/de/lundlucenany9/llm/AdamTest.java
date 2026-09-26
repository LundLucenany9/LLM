package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class AdamTest {

    @Test
    void updatesParametersUsingGradients() {
        Tensor parameter = new Tensor(2);
        parameter.set(1.0f, 0);
        parameter.set(2.0f, 1);

        Tensor gradient = new Tensor(2);
        gradient.set(0.5f, 0);
        gradient.set(-1.0f, 1);

        Adam optimizer = new Adam(0.1f);

        optimizer.step(
                new Tensor[]{parameter},
                new Tensor[]{gradient}
        );

        assertEquals(0.9f, parameter.get(0), 0.0001f);
        assertEquals(2.1f, parameter.get(1), 0.0001f);
    }

    @Test
    void updatesMultiDimensionalParameters() {
        Tensor parameter = new Tensor(2, 2);
        for (int i = 0; i < parameter.size(); i++) {
            parameter.setFlat(i + 1.0f, i);
        }

        Tensor gradient = new Tensor(2, 2);
        gradient.fill(0.5f);

        Adam optimizer = new Adam(0.1f);
        optimizer.step(
                new Tensor[]{parameter},
                new Tensor[]{gradient}
        );

        for (int i = 0; i < parameter.size(); i++) {
            assertEquals(i + 0.9f, parameter.getFlat(i), 0.0001f);
        }
    }
}

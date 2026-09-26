package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class LanguageModelParametersTest {

    @Test
    void returnsAllTrainableParameters() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 2, 16
        );

        Tensor[] parameters = model.getParameters();

        // 1 embedding + 2 transformer blocks * 20 + 2 language-model head
        assertEquals(47, parameters.length);
    }

    @Test
    void returnsAllParameterGradientsAfterBackward() {
        LanguageModel model = new LanguageModel(
                10, 4, 2, 8, 2, 16
        );

        int[] tokenIds = {1, 3, 5};
        Tensor outputGradient = new Tensor(3, 10);

        model.backward(tokenIds, outputGradient);

        Tensor[] parameters = model.getParameters();
        Tensor[] gradients = model.getParameterGradients();

        assertEquals(parameters.length, gradients.length);

        for (int i = 0; i < parameters.length; i++) {
            assertEquals(parameters[i].shape(0), gradients[i].shape(0));
            assertEquals(parameters[i].rank(), gradients[i].rank());

            for (int dimension = 0; dimension < parameters[i].rank(); dimension++) {
                assertEquals(
                        parameters[i].shape(dimension),
                        gradients[i].shape(dimension)
                );
            }
        }
    }
}

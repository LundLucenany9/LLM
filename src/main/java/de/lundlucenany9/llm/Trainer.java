package de.lundlucenany9.llm;

public final class Trainer {

    private final LanguageModel model;
    private final DataLoader dataLoader;
    private final Optimizer optimizer;

    public Trainer(
            LanguageModel model,
            DataLoader dataLoader,
            Optimizer optimizer
    ) {
        if (model == null || dataLoader == null || optimizer == null) {
            throw new IllegalArgumentException(
                    "Model, data loader and optimizer must not be null"
            );
        }

        this.model = model;
        this.dataLoader = dataLoader;
        this.optimizer = optimizer;
    }

    public float trainEpoch() {
        dataLoader.reset();

        float totalLoss = 0.0f;
        int sequenceCount = 0;

        while (dataLoader.hasNext()) {
            DataLoader.Batch batch = dataLoader.nextBatch();

            model.zeroGradients();

            for (int i = 0; i < batch.inputs().length; i++) {
                Tensor logits = model.forward(batch.inputs()[i]);

                totalLoss += CrossEntropyLoss.forward(
                        logits,
                        batch.targets()[i]
                );
                sequenceCount++;

                Tensor outputGradient = CrossEntropyLoss.backward(
                        logits,
                        batch.targets()[i]
                );

                model.backward(batch.inputs()[i], outputGradient);
            }

            Tensor[] gradients = model.getParameterGradients();
            averageGradients(gradients, batch.inputs().length);

            optimizer.step(model.getParameters(), gradients);
        }

        if (sequenceCount == 0) {
            throw new IllegalStateException(
                    "Data loader did not provide any sequences"
            );
        }

        return totalLoss / sequenceCount;
    }

    private void averageGradients(Tensor[] gradients, int count) {
        if (count <= 0) {
            throw new IllegalArgumentException(
                    "Batch must contain at least one sequence"
            );
        }

        for (Tensor gradient : gradients) {
            for (int i = 0; i < gradient.size(); i++) {
                gradient.setFlat(
                        gradient.getFlat(i) / count,
                        i
                );
            }
        }
    }
}

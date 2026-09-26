package de.lundlucenany9.llm;

public final class CudaTrainer implements AutoCloseable {
    private final CudaLanguageModel model;
    private final DataLoader dataLoader;
    private final CudaOptimizer optimizer;

    public CudaTrainer(CudaLanguageModel model, DataLoader dataLoader, Object optimizer) {
        if (model == null || dataLoader == null || optimizer == null) {
            throw new IllegalArgumentException("Model, data loader and optimizer must not be null");
        }
        if (!(optimizer instanceof CudaOptimizer cudaOptimizer)) {
            throw new IllegalArgumentException("Optimizer must implement CudaOptimizer");
        }
        this.model = model;
        this.dataLoader = dataLoader;
        this.optimizer = cudaOptimizer;
    }

    @Override
    public void close() {
        optimizer.close();
    }

    public float trainEpoch() {
        dataLoader.reset();
        float totalLoss = 0.0f;
        int sequenceCount = 0;

        while (dataLoader.hasNext()) {
            DataLoader.Batch batch = dataLoader.nextBatch();
            if (batch.inputs().length == 0) {
                throw new IllegalStateException("Batch must contain at least one sequence");
            }

            model.zeroGradients();

            for (int i = 0; i < batch.inputs().length; i++) {
                int[] input = batch.inputs()[i];
                int[] target = batch.targets()[i];
                try (CudaTensor logits = model.forward(input);
                     CudaCrossEntropyLoss.Result loss = CudaCrossEntropyLoss.forwardAndBackward(logits, target)) {
                    totalLoss += loss.loss();
                    model.backward(input, loss.gradient()).close();
                }
                sequenceCount++;
            }

            CudaTensor[] gradients = model.getParameterGradients();
            float scale = 1.0f / batch.inputs().length;
            for (CudaTensor gradient : gradients) {
                gradient.scaleInPlace(scale);
            }
            optimizer.step(model.getParameters(), gradients);
        }

        if (sequenceCount == 0) {
            throw new IllegalStateException("Data loader did not provide any sequences");
        }
        return totalLoss / sequenceCount;
    }
}

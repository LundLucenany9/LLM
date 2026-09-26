package de.lundlucenany9.llm;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Binary checkpoint format for the CUDA language model and CudaAdam state.
 *
 * The checkpoint stores model parameters and, when Adam has been initialized,
 * both Adam moment tensors and the optimizer step. Gradients are intentionally
 * not stored because they are transient training state.
 */
public final class CudaCheckpoint {
    private static final int MAGIC = 0x4C4C4D43; // "LLMC"
    private static final int VERSION = 1;

    private CudaCheckpoint() {
    }

    public static void save(Path path, CudaLanguageModel model, CudaAdam optimizer)
            throws IOException {
        if (path == null || model == null || optimizer == null) {
            throw new IllegalArgumentException("Path, model and optimizer must not be null");
        }

        CudaTensor[] parameters = model.getParameters();
        CudaTensor[] firstMoments = optimizer.getFirstMoments();
        CudaTensor[] secondMoments = optimizer.getSecondMoments();

        if ((firstMoments == null) != (secondMoments == null)) {
            throw new IllegalStateException("Adam state is incomplete");
        }
        if (firstMoments != null && firstMoments.length != parameters.length) {
            throw new IllegalStateException("Adam state does not match model parameter count");
        }

        Path parent = path.toAbsolutePath().getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }

        try (DataOutputStream out = new DataOutputStream(
                new BufferedOutputStream(Files.newOutputStream(path)))) {
            out.writeInt(MAGIC);
            out.writeInt(VERSION);
            out.writeInt(model.getVocabularySize());
            out.writeInt(model.getMaxSequenceLength());
            out.writeInt(parameters.length);

            for (CudaTensor parameter : parameters) {
                writeTensor(out, parameter);
            }

            out.writeBoolean(firstMoments != null);
            out.writeFloat(optimizer.getLearningRate());
            out.writeFloat(optimizer.getBeta1());
            out.writeFloat(optimizer.getBeta2());
            out.writeFloat(optimizer.getEpsilon());

            if (firstMoments != null) {
                out.writeInt(optimizer.getStep());
                for (int i = 0; i < parameters.length; i++) {
                    requireSameShape(parameters[i], firstMoments[i], "first moment", i);
                    requireSameShape(parameters[i], secondMoments[i], "second moment", i);
                    writeTensor(out, firstMoments[i]);
                    writeTensor(out, secondMoments[i]);
                }
            }
        }
    }

    public static void load(Path path, CudaLanguageModel model, CudaAdam optimizer)
            throws IOException {
        if (path == null || model == null || optimizer == null) {
            throw new IllegalArgumentException("Path, model and optimizer must not be null");
        }

        CudaTensor[] parameters = model.getParameters();
        TensorData[] parameterData;
        TensorData[] firstData = null;
        TensorData[] secondData = null;
        int step;
        float learningRate;
        float beta1;
        float beta2;
        float epsilon;

        try (DataInputStream in = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(path)))) {
            if (in.readInt() != MAGIC) {
                throw new IOException("Invalid LLM checkpoint");
            }
            int version = in.readInt();
            if (version != VERSION) {
                throw new IOException("Unsupported checkpoint version: " + version);
            }

            int vocabularySize = in.readInt();
            int maxSequenceLength = in.readInt();
            int parameterCount = in.readInt();

            if (vocabularySize != model.getVocabularySize()
                    || maxSequenceLength != model.getMaxSequenceLength()) {
                throw new IOException("Checkpoint model configuration does not match target model");
            }
            if (parameterCount != parameters.length) {
                throw new IOException("Checkpoint parameter count does not match target model");
            }

            parameterData = new TensorData[parameterCount];
            for (int i = 0; i < parameterCount; i++) {
                parameterData[i] = readTensor(in);
                requireSameShape(parameters[i], parameterData[i], "parameter", i);
            }

            boolean hasOptimizerState = in.readBoolean();
            learningRate = in.readFloat();
            beta1 = in.readFloat();
            beta2 = in.readFloat();
            epsilon = in.readFloat();

            requireOptimizerConfiguration(optimizer, learningRate, beta1, beta2, epsilon);

            if (hasOptimizerState) {
                step = in.readInt();
                if (step < 0) {
                    throw new IOException("Invalid Adam step");
                }

                firstData = new TensorData[parameterCount];
                secondData = new TensorData[parameterCount];
                for (int i = 0; i < parameterCount; i++) {
                    firstData[i] = readTensor(in);
                    secondData[i] = readTensor(in);
                    requireSameShape(parameters[i], firstData[i], "first moment", i);
                    requireSameShape(parameters[i], secondData[i], "second moment", i);
                }
            } else {
                step = 0;
            }
        }

        CudaTensor[] firstMoments = null;
        CudaTensor[] secondMoments = null;
        try {
            for (int i = 0; i < parameters.length; i++) {
                try (CudaTensor source = parameterData[i].toCudaTensor()) {
                    parameters[i].copyFrom(source);
                }
            }

            if (firstData != null) {
                firstMoments = new CudaTensor[firstData.length];
                secondMoments = new CudaTensor[secondData.length];
                for (int i = 0; i < firstData.length; i++) {
                    firstMoments[i] = firstData[i].toCudaTensor();
                    secondMoments[i] = secondData[i].toCudaTensor();
                }
                optimizer.restoreState(step, firstMoments, secondMoments);
                firstMoments = null;
                secondMoments = null;
            }
        } finally {
            closeAll(firstMoments);
            closeAll(secondMoments);
        }
    }

    private static void requireOptimizerConfiguration(
            CudaAdam optimizer,
            float learningRate,
            float beta1,
            float beta2,
            float epsilon
    ) throws IOException {
        if (Float.floatToIntBits(optimizer.getLearningRate()) != Float.floatToIntBits(learningRate)
                || Float.floatToIntBits(optimizer.getBeta1()) != Float.floatToIntBits(beta1)
                || Float.floatToIntBits(optimizer.getBeta2()) != Float.floatToIntBits(beta2)
                || Float.floatToIntBits(optimizer.getEpsilon()) != Float.floatToIntBits(epsilon)) {
            throw new IOException("Checkpoint Adam configuration does not match target optimizer");
        }
    }

    private static void writeTensor(DataOutputStream out, CudaTensor tensor) throws IOException {
        int[] shape = tensor.shape();
        out.writeInt(shape.length);
        for (int dimension : shape) {
            out.writeInt(dimension);
        }

        Tensor cpu = tensor.toTensor();
        for (int i = 0; i < cpu.size(); i++) {
            out.writeFloat(cpu.getFlat(i));
        }
    }

    private static TensorData readTensor(DataInputStream in) throws IOException {
        int rank = in.readInt();
        if (rank <= 0 || rank > 8) {
            throw new IOException("Invalid tensor rank: " + rank);
        }

        int[] shape = new int[rank];
        long size = 1;
        for (int i = 0; i < rank; i++) {
            shape[i] = in.readInt();
            if (shape[i] <= 0) {
                throw new IOException("Invalid tensor dimension");
            }
            size *= shape[i];
            if (size > Integer.MAX_VALUE) {
                throw new IOException("Tensor is too large");
            }
        }

        float[] values = new float[(int) size];
        for (int i = 0; i < values.length; i++) {
            values[i] = in.readFloat();
        }
        return new TensorData(shape, values);
    }

    private static void requireSameShape(
            CudaTensor expected,
            CudaTensor actual,
            String type,
            int index
    ) {
        if (actual == null || !expected.hasSameShape(actual)) {
            throw new IllegalArgumentException(
                    "Checkpoint " + type + " shape does not match parameter " + index
            );
        }
    }

    private static void requireSameShape(
            CudaTensor expected,
            TensorData actual,
            String type,
            int index
    ) throws IOException {
        if (actual == null) {
            throw new IOException("Checkpoint " + type + " is missing for parameter " + index);
        }
        int[] expectedShape = expected.shape();
        if (expectedShape.length != actual.shape.length) {
            throw new IOException("Checkpoint " + type + " shape does not match parameter " + index);
        }
        for (int i = 0; i < expectedShape.length; i++) {
            if (expectedShape[i] != actual.shape[i]) {
                throw new IOException("Checkpoint " + type + " shape does not match parameter " + index);
            }
        }
    }

    private static void closeAll(CudaTensor[] tensors) {
        if (tensors == null) return;
        for (CudaTensor tensor : tensors) {
            if (tensor != null) tensor.close();
        }
    }

    private record TensorData(int[] shape, float[] values) {
        CudaTensor toCudaTensor() {
            Tensor tensor = new Tensor(shape);
            for (int i = 0; i < values.length; i++) {
                tensor.setFlat(values[i], i);
            }
            return new CudaTensor(tensor);
        }
    }
}

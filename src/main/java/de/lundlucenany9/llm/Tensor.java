package de.lundlucenany9.llm;

import java.util.Arrays;

public class Tensor {

    private final float[] data;
    private final int[] shape;

    public Tensor(int... shape) {
        if (shape.length == 0) {
            throw new IllegalArgumentException("Tensor needs at least one dimension");
        }

        this.shape = shape.clone();

        int size = 1;

        for (int dimension : shape) {
            if (dimension <= 0) {
                throw new IllegalArgumentException("Dimensions must be greater than zero");
            }

            size *= dimension;
        }

        this.data = new float[size];
    }

    @Override
    public boolean equals(Object obj) {
        if(!(obj instanceof Tensor other)) return false;
        if(this == other) return true;
        if(!Arrays.equals(other.shape, shape)) return false;
        return Arrays.equals(other.data, data);
    }

    @Override
    public int hashCode() {
        int result = Arrays.hashCode(shape);
        result = 31 * result + Arrays.hashCode(data);
        return result;
    }

    public int rank() {
        return shape.length;
    }

    public int size() {
        return data.length;
    }

    public int shape(int dimension) {
        return shape[dimension];
    }

    public int[] shape() {
        return shape.clone();
    }

    public float get(int... indices) {
        return data[indexOf(indices)];
    }

    public void set(float value, int... indices) {
        data[indexOf(indices)] = value;
    }

    public float getFlat(int index) {
        if (index < 0 || index >= data.length) {
            throw new IndexOutOfBoundsException(
                    "Flat index " + index + " out of bounds"
            );
        }

        return data[index];
    }

    public void setFlat(float value, int index) {
        if (index < 0 || index >= data.length) {
            throw new IndexOutOfBoundsException(
                    "Flat index " + index + " out of bounds"
            );
        }

        data[index] = value;
    }

    public void fill(float value) {
        Arrays.fill(data, value);
    }

    public Tensor add(Tensor other) {
        int[] resultShape = broadcastShape(shape, other.shape);
        Tensor result = new Tensor(resultShape);

        for (int i = 0; i < result.data.length; i++) {
            result.data[i] = data[broadcastIndex(i, resultShape)]
                    + other.data[other.broadcastIndex(i, resultShape)];
        }

        return result;
    }

    public Tensor subtract(Tensor other) {
        int[] resultShape = broadcastShape(shape, other.shape);
        Tensor result = new Tensor(resultShape);

        for (int i = 0; i < result.data.length; i++) {
            result.data[i] = data[broadcastIndex(i, resultShape)]
                    - other.data[other.broadcastIndex(i, resultShape)];
        }

        return result;
    }

    private int[] broadcastShape(int[] first, int[] second) {
        if (first.length < second.length) {
            return broadcastShape(second, first);
        }

        int[] resultShape = first.clone();
        int offset = first.length - second.length;

        for (int i = 0; i < second.length; i++) {
            int firstDimension = first[i + offset];
            int secondDimension = second[i];

            if (firstDimension != secondDimension && secondDimension != 1) {
                throw new IllegalArgumentException("Tensor shapes cannot be broadcast");
            }

            resultShape[i + offset] = Math.max(firstDimension, secondDimension);
        }

        return resultShape;
    }

    private int broadcastIndex(int flatIndex, int[] resultShape) {
        int index = 0;
        int resultRank = resultShape.length;
        int offset = resultRank - shape.length;

        for (int i = 0; i < shape.length; i++) {
            int resultDimension = i + offset;
            int coordinate = flatIndex;

            for (int j = resultDimension + 1; j < resultRank; j++) {
                coordinate /= resultShape[j];
            }

            coordinate %= resultShape[resultDimension];

            if (shape[i] == 1) {
                coordinate = 0;
            }

            index = index * shape[i] + coordinate;
        }

        return index;
    }

    public Tensor multiply(Tensor other) {
        int[] resultShape = broadcastShape(shape, other.shape);
        Tensor result = new Tensor(resultShape);

        for (int i = 0; i < result.data.length; i++) {
            result.data[i] = data[broadcastIndex(i, resultShape)]
                    * other.data[other.broadcastIndex(i, resultShape)];
        }

        return result;
    }

    public Tensor multiply(float scalar) {
        Tensor result = new Tensor(shape);

        for (int i = 0; i < data.length; i++) {
            result.data[i] = data[i] * scalar;
        }

        return result;
    }

    public Tensor matmul(Tensor other) {
        if (rank() != 2 || other.rank() != 2) {
            throw new IllegalArgumentException("matmul requires two 2D tensors");
        }

        if (shape[1] != other.shape[0]) {
            throw new IllegalArgumentException("Tensor dimensions do not match for matmul");
        }

        int rows = shape[0];
        int inner = shape[1];
        int columns = other.shape[1];

        Tensor result = new Tensor(rows, columns);

        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < columns; j++) {
                float sum = 0.0f;

                for (int k = 0; k < inner; k++) {
                    sum += get(i, k) * other.get(k, j);
                }

                result.set(sum, i, j);
            }
        }

        return result;
    }

    public Tensor transpose() {
        if (rank() != 2) {
            throw new IllegalArgumentException("transpose requires a 2D tensor");
        }

        Tensor result = new Tensor(shape[1], shape[0]);

        for (int i = 0; i < shape[0]; i++) {
            for (int j = 0; j < shape[1]; j++) {
                result.set(get(i, j), j, i);
            }
        }

        return result;
    }

    public float sum() {
        float result = 0.0f;

        for (float value : data) {
            result += value;
        }

        return result;
    }

    public float mean() {
        return sum() / size();
    }

    public Tensor exp() {
        Tensor result = new Tensor(shape);

        for (int i = 0; i < data.length; i++) {
            result.data[i] = (float) Math.exp(data[i]);
        }

        return result;
    }

    public Tensor sqrt() {
        Tensor result = new Tensor(shape);

        for (int i = 0; i < data.length; i++) {
            result.data[i] = (float) Math.sqrt(data[i]);
        }

        return result;
    }

    public Tensor log() {
        Tensor result = new Tensor(shape);

        for (int i = 0; i < data.length; i++) {
            result.data[i] = (float) Math.log(data[i]);
        }

        return result;
    }

    public Tensor softmax() {
        if (rank() == 1) {
            return softmax1D();
        }

        if (rank() == 2) {
            Tensor output = new Tensor(shape());

            for (int row = 0; row < shape(0); row++) {
                Tensor rowTensor = new Tensor(shape(1));

                for (int column = 0; column < shape(1); column++) {
                    rowTensor.set(get(row, column), column);
                }

                Tensor rowSoftmax = rowTensor.softmax1D();

                for (int column = 0; column < shape(1); column++) {
                    output.set(rowSoftmax.get(column), row, column);
                }
            }

            return output;
        }

        throw new IllegalArgumentException(
                "Softmax is only supported for 1D and 2D tensors"
        );
    }

    private Tensor softmax1D() {
        Tensor output = new Tensor(shape());

        float max = get(0);

        for (int i = 1; i < size(); i++) {
            max = Math.max(max, get(i));
        }

        float sum = 0.0f;

        for (int i = 0; i < size(); i++) {
            float value = (float) Math.exp(get(i) - max);
            output.set(value, i);
            sum += value;
        }

        for (int i = 0; i < size(); i++) {
            output.set(output.get(i) / sum, i);
        }

        return output;
    }

    public int argmax() {
        int maxIndex = 0;

        for (int i = 1; i < data.length; i++) {
            if (data[i] > data[maxIndex]) {
                maxIndex = i;
            }
        }

        return maxIndex;
    }

    public Tensor reshape(int... newShape) {
        int newSize = 1;

        for (int dimension : newShape) {
            if (dimension <= 0) {
                throw new IllegalArgumentException("Dimensions must be greater than zero");
            }

            newSize *= dimension;
        }

        if (newSize != size()) {
            throw new IllegalArgumentException("New shape must contain the same number of elements");
        }

        Tensor result = new Tensor(newShape);
        System.arraycopy(data, 0, result.data, 0, data.length);

        return result;
    }

    private int indexOf(int... indices) {
        if (indices.length != shape.length) {
            throw new IllegalArgumentException(
                    "Expected " + shape.length + " indices, got " + indices.length
            );
        }

        int index = 0;

        for (int i = 0; i < shape.length; i++) {
            if (indices[i] < 0 || indices[i] >= shape[i]) {
                throw new IndexOutOfBoundsException(
                        "Index " + indices[i] + " out of bounds for dimension " + i
                );
            }

            index = index * shape[i] + indices[i];
        }

        return index;
    }

    public boolean hasSameShape(Tensor other) {
        return Arrays.equals(shape, other.shape);
    }
}

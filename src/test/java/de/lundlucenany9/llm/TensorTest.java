package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class TensorTest {

    @Test
    void createsTensorWithCorrectShape() {
        Tensor tensor = new Tensor(3, 4);

        assertEquals(2, tensor.rank());
        assertEquals(3, tensor.shape(0));
        assertEquals(4, tensor.shape(1));
        assertEquals(12, tensor.size());
    }

    @Test
    void storesAndReadsValueWithCoordinates() {
        Tensor tensor = new Tensor(3, 4);

        tensor.set(42.0f, 2, 3);

        assertEquals(42.0f, tensor.get(2, 3));
    }

    @Test
    void storesAndReadsValueWithFlatIndex() {
        Tensor tensor = new Tensor(2, 3);

        tensor.setFlat(42.0f, 4);

        assertEquals(42.0f, tensor.getFlat(4));
    }

    @Test
    void flatIndexAccessUsesUnderlyingStorageOrder() {
        Tensor tensor = new Tensor(2, 3);

        tensor.setFlat(10.0f, 0);
        tensor.setFlat(20.0f, 1);
        tensor.setFlat(30.0f, 2);
        tensor.setFlat(40.0f, 3);
        tensor.setFlat(50.0f, 4);
        tensor.setFlat(60.0f, 5);

        assertEquals(10.0f, tensor.get(0, 0));
        assertEquals(20.0f, tensor.get(0, 1));
        assertEquals(30.0f, tensor.get(0, 2));
        assertEquals(40.0f, tensor.get(1, 0));
        assertEquals(50.0f, tensor.get(1, 1));
        assertEquals(60.0f, tensor.get(1, 2));
    }

    @Test
    void differentCoordinatesAccessDifferentValues() {
        Tensor tensor = new Tensor(3, 4);

        tensor.set(10.0f, 0, 0);
        tensor.set(20.0f, 0, 1);
        tensor.set(30.0f, 1, 0);
        tensor.set(40.0f, 2, 3);

        assertEquals(10.0f, tensor.get(0, 0));
        assertEquals(20.0f, tensor.get(0, 1));
        assertEquals(30.0f, tensor.get(1, 0));
        assertEquals(40.0f, tensor.get(2, 3));
    }

    @Test
    void supportsThreeDimensionalTensor() {
        Tensor tensor = new Tensor(2, 3, 4);

        tensor.set(123.0f, 1, 2, 3);

        assertEquals(123.0f, tensor.get(1, 2, 3));
    }

    @Test
    void differentThreeDimensionalCoordinatesAccessDifferentValues() {
        Tensor tensor = new Tensor(2, 3, 4);

        tensor.set(10.0f, 0, 0, 0);
        tensor.set(20.0f, 0, 0, 1);
        tensor.set(30.0f, 0, 1, 0);
        tensor.set(40.0f, 1, 0, 0);
        tensor.set(50.0f, 1, 2, 3);

        assertEquals(10.0f, tensor.get(0, 0, 0));
        assertEquals(20.0f, tensor.get(0, 0, 1));
        assertEquals(30.0f, tensor.get(0, 1, 0));
        assertEquals(40.0f, tensor.get(1, 0, 0));
        assertEquals(50.0f, tensor.get(1, 2, 3));
    }


    @Test
    void fillSetsEveryElement() {
        Tensor tensor = new Tensor(2, 3, 4);

        tensor.fill(42.0f);

        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 4; k++) {
                    assertEquals(42.0f, tensor.get(i, j, k));
                }
            }
        }
    }

    @Test
    void rejectsWrongNumberOfIndices() {
        Tensor tensor = new Tensor(3, 4);

        assertThrows(IllegalArgumentException.class, () -> tensor.get(1));
        assertThrows(IllegalArgumentException.class, () -> tensor.get(1, 2, 3));
    }

    @Test
    void rejectsIndexOutsideDimension() {
        Tensor tensor = new Tensor(3, 4);

        assertThrows(IndexOutOfBoundsException.class, () -> tensor.get(3, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> tensor.get(0, 4));
        assertThrows(IndexOutOfBoundsException.class, () -> tensor.get(-1, 0));
    }

    @Test
    void rejectsEmptyShape() {
        assertThrows(IllegalArgumentException.class, Tensor::new);
    }

    @Test
    void rejectsInvalidDimension() {
        assertThrows(IllegalArgumentException.class, () -> new Tensor(3, 0));
    }

    @Test
    void addsTensorWithBroadcasting() {
        Tensor tensor = new Tensor(2, 3);
        Tensor vector = new Tensor(3);

        tensor.set(1.0f, 0, 0);
        tensor.set(2.0f, 0, 1);
        tensor.set(3.0f, 0, 2);
        tensor.set(4.0f, 1, 0);
        tensor.set(5.0f, 1, 1);
        tensor.set(6.0f, 1, 2);

        vector.set(10.0f, 0);
        vector.set(20.0f, 1);
        vector.set(30.0f, 2);

        Tensor result = tensor.add(vector);

        assertEquals(11.0f, result.get(0, 0));
        assertEquals(22.0f, result.get(0, 1));
        assertEquals(33.0f, result.get(0, 2));
        assertEquals(14.0f, result.get(1, 0));
        assertEquals(25.0f, result.get(1, 1));
        assertEquals(36.0f, result.get(1, 2));
    }

    @Test
    void subtractsTensorWithBroadcasting() {
        Tensor tensor = new Tensor(2, 3);
        Tensor vector = new Tensor(3);

        tensor.set(11.0f, 0, 0);
        tensor.set(22.0f, 0, 1);
        tensor.set(33.0f, 0, 2);
        tensor.set(14.0f, 1, 0);
        tensor.set(25.0f, 1, 1);
        tensor.set(36.0f, 1, 2);

        vector.set(10.0f, 0);
        vector.set(20.0f, 1);
        vector.set(30.0f, 2);

        Tensor result = tensor.subtract(vector);

        assertEquals(1.0f, result.get(0, 0));
        assertEquals(2.0f, result.get(0, 1));
        assertEquals(3.0f, result.get(0, 2));
        assertEquals(4.0f, result.get(1, 0));
        assertEquals(5.0f, result.get(1, 1));
        assertEquals(6.0f, result.get(1, 2));
    }

    @Test
    void multipliesTensorWithBroadcasting() {
        Tensor tensor = new Tensor(2, 3);
        Tensor vector = new Tensor(3);

        tensor.set(1.0f, 0, 0);
        tensor.set(2.0f, 0, 1);
        tensor.set(3.0f, 0, 2);
        tensor.set(4.0f, 1, 0);
        tensor.set(5.0f, 1, 1);
        tensor.set(6.0f, 1, 2);

        vector.set(10.0f, 0);
        vector.set(20.0f, 1);
        vector.set(30.0f, 2);

        Tensor result = tensor.multiply(vector);

        assertEquals(10.0f, result.get(0, 0));
        assertEquals(40.0f, result.get(0, 1));
        assertEquals(90.0f, result.get(0, 2));
        assertEquals(40.0f, result.get(1, 0));
        assertEquals(100.0f, result.get(1, 1));
        assertEquals(180.0f, result.get(1, 2));
    }

    @Test
    void broadcastingRejectsIncompatibleShapes() {
        Tensor tensor = new Tensor(2, 3);
        Tensor other = new Tensor(2);

        assertThrows(IllegalArgumentException.class, () -> tensor.add(other));
    }

    @Test
    void addsTensorsElementwise() {
        Tensor a = new Tensor(3);
        Tensor b = new Tensor(3);

        a.set(1.0f, 0);
        a.set(2.0f, 1);
        a.set(3.0f, 2);

        b.set(4.0f, 0);
        b.set(5.0f, 1);
        b.set(6.0f, 2);

        Tensor result = a.add(b);

        assertEquals(5.0f, result.get(0));
        assertEquals(7.0f, result.get(1));
        assertEquals(9.0f, result.get(2));
    }

    @Test
    void addKeepsShape() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(2, 3);

        Tensor result = a.add(b);

        assertArrayEquals(new int[]{2, 3}, result.shape());
    }

    @Test
    void addRejectsDifferentShapes() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(3, 2);

        assertThrows(IllegalArgumentException.class, () -> a.add(b));
    }

    @Test
    void subtractTensorsElementwise() {
        Tensor a = new Tensor(3);
        Tensor b = new Tensor(3);

        a.set(4.0f, 0);
        a.set(5.0f, 1);
        a.set(6.0f, 2);

        b.set(1.0f, 0);
        b.set(2.0f, 1);
        b.set(3.0f, 2);

        Tensor result = a.subtract(b);

        assertEquals(3.0f, result.get(0));
        assertEquals(3.0f, result.get(1));
        assertEquals(3.0f, result.get(2));
    }

    @Test
    void subtractKeepsShape() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(2, 3);

        Tensor result = a.subtract(b);

        assertArrayEquals(new int[]{2, 3}, result.shape());
    }

    @Test
    void subtractRejectsDifferentShapes() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(3, 2);

        assertThrows(IllegalArgumentException.class, () -> a.subtract(b));
    }

    @Test
    void multipliesTensorsElementwise() {
        Tensor a = new Tensor(3);
        Tensor b = new Tensor(3);

        a.set(1.0f, 0);
        a.set(2.0f, 1);
        a.set(3.0f, 2);

        b.set(4.0f, 0);
        b.set(5.0f, 1);
        b.set(6.0f, 2);

        Tensor result = a.multiply(b);

        assertEquals(4.0f, result.get(0));
        assertEquals(10.0f, result.get(1));
        assertEquals(18.0f, result.get(2));
    }

    @Test
    void multiplyKeepsShape() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(2, 3);

        Tensor result = a.multiply(b);

        assertArrayEquals(new int[]{2, 3}, result.shape());
    }

    @Test
    void multiplyRejectsDifferentShapes() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(3, 2);

        assertThrows(IllegalArgumentException.class, () -> a.multiply(b));
    }

    @Test
    void multipliesMatrices() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(3, 2);

        a.set(1.0f, 0, 0);
        a.set(2.0f, 0, 1);
        a.set(3.0f, 0, 2);
        a.set(4.0f, 1, 0);
        a.set(5.0f, 1, 1);
        a.set(6.0f, 1, 2);

        b.set(7.0f, 0, 0);
        b.set(8.0f, 0, 1);
        b.set(9.0f, 1, 0);
        b.set(10.0f, 1, 1);
        b.set(11.0f, 2, 0);
        b.set(12.0f, 2, 1);

        Tensor result = a.matmul(b);

        assertEquals(58.0f, result.get(0, 0));
        assertEquals(64.0f, result.get(0, 1));
        assertEquals(139.0f, result.get(1, 0));
        assertEquals(154.0f, result.get(1, 1));
    }

    @Test
    void matmulProducesCorrectShape() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(3, 4);

        Tensor result = a.matmul(b);

        assertArrayEquals(new int[]{2, 4}, result.shape());
    }

    @Test
    void matmulRejectsIncompatibleDimensions() {
        Tensor a = new Tensor(2, 3);
        Tensor b = new Tensor(4, 2);

        assertThrows(IllegalArgumentException.class, () -> a.matmul(b));
    }

    @Test
    void matmulRejectsNonTwoDimensionalTensors() {
        Tensor a = new Tensor(2, 3, 4);
        Tensor b = new Tensor(4, 2);

        assertThrows(IllegalArgumentException.class, () -> a.matmul(b));
    }

    @Test
    void multipliesTensorByScalar() {
        Tensor tensor = new Tensor(3);

        tensor.set(1.0f, 0);
        tensor.set(2.0f, 1);
        tensor.set(3.0f, 2);

        Tensor result = tensor.multiply(2.5f);

        assertEquals(2.5f, result.get(0));
        assertEquals(5.0f, result.get(1));
        assertEquals(7.5f, result.get(2));
    }

    @Test
    void scalarMultiplicationKeepsShape() {
        Tensor tensor = new Tensor(2, 3);

        Tensor result = tensor.multiply(2.0f);

        assertArrayEquals(new int[]{2, 3}, result.shape());
    }

    @Test
    void scalarMultiplicationDoesNotModifyOriginal() {
        Tensor tensor = new Tensor(2);

        tensor.set(3.0f, 0);
        tensor.set(4.0f, 1);

        Tensor result = tensor.multiply(2.0f);

        assertEquals(3.0f, tensor.get(0));
        assertEquals(4.0f, tensor.get(1));

        assertEquals(6.0f, result.get(0));
        assertEquals(8.0f, result.get(1));
    }

    @Test
    void transposesMatrix() {
        Tensor tensor = new Tensor(2, 3);

        tensor.set(1.0f, 0, 0);
        tensor.set(2.0f, 0, 1);
        tensor.set(3.0f, 0, 2);
        tensor.set(4.0f, 1, 0);
        tensor.set(5.0f, 1, 1);
        tensor.set(6.0f, 1, 2);

        Tensor result = tensor.transpose();

        assertEquals(1.0f, result.get(0, 0));
        assertEquals(4.0f, result.get(0, 1));
        assertEquals(2.0f, result.get(1, 0));
        assertEquals(5.0f, result.get(1, 1));
        assertEquals(3.0f, result.get(2, 0));
        assertEquals(6.0f, result.get(2, 1));
    }

    @Test
    void transposeSwapsShape() {
        Tensor tensor = new Tensor(2, 3);

        Tensor result = tensor.transpose();

        assertArrayEquals(new int[]{3, 2}, result.shape());
    }

    @Test
    void sumReturnsSumOfAllElements() {
        Tensor tensor = new Tensor(2, 3);

        tensor.set(1.0f, 0, 0);
        tensor.set(2.0f, 0, 1);
        tensor.set(3.0f, 0, 2);
        tensor.set(4.0f, 1, 0);
        tensor.set(5.0f, 1, 1);
        tensor.set(6.0f, 1, 2);

        assertEquals(21.0f, tensor.sum());
    }

    @Test
    void calculatesMean() {
        Tensor tensor = new Tensor(3);

        tensor.set(2.0f, 0);
        tensor.set(4.0f, 1);
        tensor.set(6.0f, 2);

        assertEquals(4.0f, tensor.mean());
    }

    @Test
    void calculatesExponentialElementwise() {
        Tensor tensor = new Tensor(3);

        tensor.set(0.0f, 0);
        tensor.set(1.0f, 1);
        tensor.set(2.0f, 2);

        Tensor result = tensor.exp();

        assertEquals(1.0f, result.get(0), 1e-6f);
        assertEquals((float) Math.E, result.get(1), 1e-6f);
        assertEquals((float) Math.exp(2.0), result.get(2), 1e-6f);
    }

    @Test
    void calculatesSquareRootElementwise() {
        Tensor tensor = new Tensor(3);

        tensor.set(0.0f, 0);
        tensor.set(4.0f, 1);
        tensor.set(9.0f, 2);

        Tensor result = tensor.sqrt();

        assertEquals(0.0f, result.get(0), 1e-6f);
        assertEquals(2.0f, result.get(1), 1e-6f);
        assertEquals(3.0f, result.get(2), 1e-6f);
    }

    @Test
    void calculatesLogElementwise() {
        Tensor tensor = new Tensor(3);

        tensor.set(1.0f, 0);
        tensor.set((float) Math.E, 1);
        tensor.set((float) Math.exp(2.0), 2);

        Tensor result = tensor.log();

        assertEquals(0.0f, result.get(0), 1e-6f);
        assertEquals(1.0f, result.get(1), 1e-6f);
        assertEquals(2.0f, result.get(2), 1e-6f);
    }

    @Test
    void calculatesSoftmax() {
        Tensor tensor = new Tensor(3);

        tensor.set(1.0f, 0);
        tensor.set(2.0f, 1);
        tensor.set(3.0f, 2);

        Tensor result = tensor.softmax();

        float sum = (float) (Math.exp(1.0) + Math.exp(2.0) + Math.exp(3.0));

        assertEquals((float) Math.exp(1.0) / sum, result.get(0), 1e-6f);
        assertEquals((float) Math.exp(2.0) / sum, result.get(1), 1e-6f);
        assertEquals((float) Math.exp(3.0) / sum, result.get(2), 1e-6f);
    }

    @Test
    void softmaxSumsToOne() {
        Tensor tensor = new Tensor(3);

        tensor.set(1.0f, 0);
        tensor.set(2.0f, 1);
        tensor.set(3.0f, 2);

        Tensor result = tensor.softmax();

        assertEquals(1.0f, result.sum(), 1e-6f);
    }

    @Test
    void softmaxRejectsTensorsWithMoreThanTwoDimensions() {
        Tensor tensor = new Tensor(2, 3, 4);

        assertThrows(
                IllegalArgumentException.class,
                tensor::softmax
        );
    }

    @Test
    void findsIndexOfLargestElement() {
        Tensor tensor = new Tensor(4);

        tensor.set(0.1f, 0);
        tensor.set(0.7f, 1);
        tensor.set(0.2f, 2);
        tensor.set(0.4f, 3);

        assertEquals(1, tensor.argmax());
    }

    @Test
    void argmaxReturnsFirstIndexWhenValuesAreEqual() {
        Tensor tensor = new Tensor(4);

        tensor.set(5.0f, 0);
        tensor.set(2.0f, 1);
        tensor.set(5.0f, 2);
        tensor.set(1.0f, 3);

        assertEquals(0, tensor.argmax());
    }

    @Test
    void reshapesTensor() {
        Tensor tensor = new Tensor(2, 3);

        tensor.set(1.0f, 0, 0);
        tensor.set(2.0f, 0, 1);
        tensor.set(3.0f, 0, 2);
        tensor.set(4.0f, 1, 0);
        tensor.set(5.0f, 1, 1);
        tensor.set(6.0f, 1, 2);

        Tensor result = tensor.reshape(3, 2);

        assertArrayEquals(new int[]{3, 2}, result.shape());
        assertEquals(1.0f, result.get(0, 0));
        assertEquals(2.0f, result.get(0, 1));
        assertEquals(3.0f, result.get(1, 0));
        assertEquals(4.0f, result.get(1, 1));
        assertEquals(5.0f, result.get(2, 0));
        assertEquals(6.0f, result.get(2, 1));
    }

    @Test
    void reshapeKeepsNumberOfElements() {
        Tensor tensor = new Tensor(2, 3, 4);

        Tensor result = tensor.reshape(4, 6);

        assertEquals(tensor.size(), result.size());
    }

    @Test
    void reshapeRejectsDifferentElementCount() {
        Tensor tensor = new Tensor(2, 3);

        assertThrows(
                IllegalArgumentException.class,
                () -> tensor.reshape(4, 2)
        );
    }

    @Test
    void reshapeRejectsInvalidDimension() {
        Tensor tensor = new Tensor(2, 3);

        assertThrows(
                IllegalArgumentException.class,
                () -> tensor.reshape(0, 6)
        );
    }

    @Test
    void transposeRejectsNonTwoDimensionalTensors() {
        Tensor tensor = new Tensor(2, 3, 4);

        assertThrows(
                IllegalArgumentException.class,
                tensor::transpose
        );
    }

    @Test
    void softmaxWorksForEachRowOfTwoDimensionalTensor() {
        Tensor input = new Tensor(2, 3);

        input.set(1.0f, 0, 0);
        input.set(2.0f, 0, 1);
        input.set(3.0f, 0, 2);

        input.set(4.0f, 1, 0);
        input.set(5.0f, 1, 1);
        input.set(6.0f, 1, 2);

        Tensor output = input.softmax();

        assertEquals(2, output.rank());

        assertEquals(
                1.0f,
                output.get(0, 0)
                        + output.get(0, 1)
                        + output.get(0, 2),
                0.0001f
        );

        assertEquals(
                1.0f,
                output.get(1, 0)
                        + output.get(1, 1)
                        + output.get(1, 2),
                0.0001f
        );
    }

    @Test
    void softmaxIsNumericallyStableForLargeValues() {
        Tensor input = new Tensor(2, 3);

        input.set(1000.0f, 0, 0);
        input.set(1001.0f, 0, 1);
        input.set(1002.0f, 0, 2);

        input.set(2000.0f, 1, 0);
        input.set(2001.0f, 1, 1);
        input.set(2002.0f, 1, 2);

        Tensor output = input.softmax();

        for (int row = 0; row < 2; row++) {
            for (int column = 0; column < 3; column++) {
                assertFalse(Float.isNaN(output.get(row, column)));
                assertFalse(Float.isInfinite(output.get(row, column)));
            }
        }
    }
}

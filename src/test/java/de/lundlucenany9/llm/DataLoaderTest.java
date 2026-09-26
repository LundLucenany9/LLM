package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DataLoaderTest {

    @Test
    void resetAllowsAnotherIteration() {
        DataLoader dataLoader = new DataLoader(
                new int[]{0, 1, 2, 3, 4},
                2,
                1,
                false
        );

        dataLoader.nextBatch();
        dataLoader.nextBatch();

        assertFalse(dataLoader.hasNext());

        dataLoader.reset();

        assertTrue(dataLoader.hasNext());
        DataLoader.Batch batch = dataLoader.nextBatch();

        assertArrayEquals(new int[]{0, 1}, batch.inputs()[0]);
        assertArrayEquals(new int[]{1, 2}, batch.targets()[0]);
    }

    @Test
    void createsNextTokenSequences() {
        int[] tokens = {10, 20, 30, 40, 50};

        DataLoader dataLoader = new DataLoader(tokens, 3, 1, false);

        DataLoader.Batch batch = dataLoader.nextBatch();

        assertEquals(1, batch.inputs().length);
        assertEquals(1, batch.targets().length);

        assertArrayEquals(
                new int[]{10, 20, 30},
                batch.inputs()[0]
        );
        assertArrayEquals(
                new int[]{20, 30, 40},
                batch.targets()[0]
        );
    }

    @Test
    void createsMultipleSequencesInOneBatch() {
        int[] tokens = {10, 20, 30, 40, 50, 60};

        DataLoader dataLoader = new DataLoader(tokens, 2, 2, false);

        DataLoader.Batch batch = dataLoader.nextBatch();

        assertEquals(2, batch.inputs().length);
        assertEquals(2, batch.targets().length);

        assertArrayEquals(new int[]{10, 20}, batch.inputs()[0]);
        assertArrayEquals(new int[]{20, 30}, batch.targets()[0]);

        assertArrayEquals(new int[]{30, 40}, batch.inputs()[1]);
        assertArrayEquals(new int[]{40, 50}, batch.targets()[1]);
    }

    @Test
    void returnsRemainingSequencesInLastBatch() {
        int[] tokens = {10, 20, 30, 40, 50, 60, 70};

        DataLoader dataLoader = new DataLoader(tokens, 2, 2, false);

        DataLoader.Batch firstBatch = dataLoader.nextBatch();
        DataLoader.Batch secondBatch = dataLoader.nextBatch();

        assertEquals(2, firstBatch.inputs().length);
        assertEquals(1, secondBatch.inputs().length);

        assertArrayEquals(new int[]{50, 60}, secondBatch.inputs()[0]);
        assertArrayEquals(new int[]{60, 70}, secondBatch.targets()[0]);
    }
    @Test
    void reportsWhenNoBatchIsAvailable() {
        int[] tokens = {10, 20, 30};

        DataLoader dataLoader = new DataLoader(tokens, 2, 1, false);

        dataLoader.nextBatch();

        assertEquals(false, dataLoader.hasNext());
    }
}

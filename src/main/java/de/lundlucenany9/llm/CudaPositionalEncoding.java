package de.lundlucenany9.llm;

public final class CudaPositionalEncoding implements AutoCloseable {
    private final int embeddingSize;
    private final int maxSequenceLength;
    private final CudaTensor encoding;
    private CudaTensor cachedPositions;
    private int cachedPositionRows;
    private CudaTensor cachedPositionEncoding;
    private boolean closed;

    public CudaPositionalEncoding(int embeddingSize, int maxSequenceLength) {
        if (embeddingSize <= 0 || maxSequenceLength <= 0) throw new IllegalArgumentException("Sizes must be greater than zero");
        this.embeddingSize = embeddingSize;
        this.maxSequenceLength = maxSequenceLength;
        this.encoding = new CudaTensor(new PositionalEncoding(embeddingSize, maxSequenceLength).getEncoding());
    }

    public CudaPositionalEncoding(PositionalEncoding source) {
        if (source == null) throw new IllegalArgumentException("PositionalEncoding must not be null");
        this.embeddingSize = source.getEncoding().shape(1);
        this.maxSequenceLength = source.getEncoding().shape(0);
        this.encoding = new CudaTensor(source.getEncoding());
    }

    public CudaTensor forward(CudaTensor input) {
        ensureOpen();
        if (input == null || input.rank() != 2 || input.shape(1) != embeddingSize || input.shape(0) > maxSequenceLength)
            throw new IllegalArgumentException("Input has incorrect shape");
        CudaTensor positions = sliceEncoding(input.shape(0));
        return input.add(positions);
    }

    public CudaTensor forwardAt(CudaTensor input, int position) {
        ensureOpen();
        if (input == null || input.rank() != 2 || input.shape(0) != 1 || input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Input has incorrect shape");
        }
        if (position < 0 || position >= maxSequenceLength) {
            throw new IllegalArgumentException("Position is outside the maximum sequence length");
        }
        if (cachedPositionEncoding == null) {
            cachedPositionEncoding = CudaTensor.allocate(1, embeddingSize);
        }
        CudaTensor output = CudaTensor.allocate(1, embeddingSize);
        forwardAtInto(input, position, output);
        return output;
    }

    void forwardAtInto(CudaTensor input, int position, CudaTensor output) {
        ensureOpen();
        if (input == null || input.rank() != 2 || input.shape(0) != 1 || input.shape(1) != embeddingSize) {
            throw new IllegalArgumentException("Input has incorrect shape");
        }
        if (position < 0 || position >= maxSequenceLength) {
            throw new IllegalArgumentException("Position is outside the maximum sequence length");
        }
        if (output == null || !output.hasSameShape(input)) {
            throw new IllegalArgumentException("Output has incorrect shape");
        }
        if (cachedPositionEncoding == null) cachedPositionEncoding = CudaTensor.allocate(1, embeddingSize);
        CudaKernels.copyRow(encoding.rawDevicePointer(), cachedPositionEncoding.rawDevicePointer(), embeddingSize, position, 0);
        output.copyFrom(input);
        output.addInPlace(cachedPositionEncoding);
    }

    public CudaTensor backward(CudaTensor input) {
        ensureOpen();
        if (input == null) throw new IllegalArgumentException("Input must not be null");
        return input.copy();
    }

    public CudaTensor getEncoding() { ensureOpen(); return encoding; }

    private CudaTensor sliceEncoding(int rows) {
        if (cachedPositions == null || cachedPositionRows != rows) {
            if (cachedPositions != null) cachedPositions.close();
            cachedPositions = CudaTensor.allocate(rows, embeddingSize);
            CudaKernels.copyRows(encoding.rawDevicePointer(), cachedPositions.rawDevicePointer(), rows, embeddingSize);
            cachedPositionRows = rows;
        }
        return cachedPositions;
    }

    @Override public void close() {
        if (!closed) {
            closed = true;
            if (cachedPositions != null) cachedPositions.close();
            if (cachedPositionEncoding != null) cachedPositionEncoding.close();
            encoding.close();
            cachedPositions = null;
            cachedPositionEncoding = null;
            cachedPositionRows = 0;
        }
    }
    private void ensureOpen() { if (closed) throw new IllegalStateException("CudaPositionalEncoding is already closed"); }
}
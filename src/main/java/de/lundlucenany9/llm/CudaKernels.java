package de.lundlucenany9.llm;

import jcuda.Pointer;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.CUfunction;
import jcuda.driver.CUmodule;
import jcuda.driver.JCudaDriver;
import java.io.IOException;
import java.io.InputStream;

final class CudaKernels {
    private static CUmodule module;
    private static boolean asynchronous;
    private static CUfunction argmaxFunction, transposeFunction, softmaxFunction, softmaxBackwardFunction, fusedCachedAttentionFunction, fusedQkvCachedAttentionFunction, fusedQkvCachedMultiHeadAttentionFunction;
    private static CUfunction sampleLogitsFunction;
    private static CUfunction addBiasFunction, sumColumnsFunction, sumRowsFunction, copyHeadFunction, extractHeadFunction;
    private static CUfunction scaleFunction, binaryFunction, unaryFunction, geluForwardFunction, geluBackwardFunction;
    private static CUfunction zeroFunction, embeddingGatherFunction, embeddingScatterAddFunction, copyRowsFunction, copyRowFunction, copySegmentFunction, extractColumnsFunction, insertColumnsFunction;
    private static CUfunction layerNormForwardFunction, layerNormBackwardFunction, layerNormParamGradFunction, layerNormLinearFunction;
    private static CUfunction crossEntropyForwardFunction, crossEntropyBackwardFunction, adamStepFunction;

    private CudaKernels() {}

    static synchronized void synchronize() {
        CudaContext.get();
        JCudaDriver.cuCtxSynchronize();
    }

    static synchronized void argmaxToDevice(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded();
        launch(argmaxFunction, rows, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized int argmax(CUdeviceptr input, int rows, int columns) {
        try (CudaIntBuffer result = new CudaIntBuffer(rows)) {
            argmaxToDevice(input, result.pointer(), rows, columns);
            return result.toArray()[0];
        }
    }

    static synchronized void sampleLogits(
            CUdeviceptr logits,
            CUdeviceptr weights,
            CUdeviceptr selected,
            CUdeviceptr output,
            int columns,
            float temperature,
            int topK,
            float topP,
            long seed,
            long counter
    ) {
        ensureLoaded();
        launchOne(
                sampleLogitsFunction,
                Pointer.to(new int[]{columns}),
                Pointer.to(new float[]{temperature}),
                Pointer.to(new int[]{topK}),
                Pointer.to(new float[]{topP}),
                Pointer.to(new long[]{seed}),
                Pointer.to(new long[]{counter}),
                Pointer.to(logits),
                Pointer.to(weights),
                Pointer.to(selected),
                Pointer.to(output)
        );
    }
    static synchronized void fusedQkvCachedAttention(
            CUdeviceptr qkv,
            CUdeviceptr keys,
            CUdeviceptr values,
            CUdeviceptr output,
            int cacheLength,
            int headSize,
            int embeddingSize,
            int headOffset,
            int outputOffset,
            float scale
    ) {
        ensureLoaded();
        launchSingleBlock(
                fusedQkvCachedAttentionFunction,
                Pointer.to(new int[]{cacheLength}),
                Pointer.to(new int[]{headSize}),
                Pointer.to(new int[]{embeddingSize}),
                Pointer.to(new int[]{headOffset}),
                Pointer.to(new float[]{scale}),
                Pointer.to(qkv),
                Pointer.to(keys),
                Pointer.to(values),
                Pointer.to(output),
                Pointer.to(new int[]{outputOffset})
        );
    }

    static synchronized void fusedQkvCachedMultiHeadAttention(
            CUdeviceptr qkv,
            CUdeviceptr keys,
            CUdeviceptr values,
            CUdeviceptr output,
            int numHeads,
            int cacheLength,
            int headSize,
            int embeddingSize,
            float scale
    ) {
        ensureLoaded();
        launchGrid(
                fusedQkvCachedMultiHeadAttentionFunction,
                numHeads,
                Pointer.to(new int[]{numHeads}),
                Pointer.to(new int[]{cacheLength}),
                Pointer.to(new int[]{headSize}),
                Pointer.to(new int[]{embeddingSize}),
                Pointer.to(new float[]{scale}),
                Pointer.to(qkv),
                Pointer.to(keys),
                Pointer.to(values),
                Pointer.to(output)
        );
    }

    static synchronized void fusedCachedAttention(
            CUdeviceptr query,
            CUdeviceptr keys,
            CUdeviceptr values,
            CUdeviceptr output,
            int cacheLength,
            int headSize,
            int outputOffset,
            float scale
    ) {
        ensureLoaded();
        launchSingleBlock(
                fusedCachedAttentionFunction,
                Pointer.to(new int[]{cacheLength}),
                Pointer.to(new int[]{headSize}),
                Pointer.to(new float[]{scale}),
                Pointer.to(query),
                Pointer.to(keys),
                Pointer.to(values),
                Pointer.to(output),
                Pointer.to(new int[]{outputOffset})
        );
    }

    static synchronized void transpose(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(transposeFunction, rows * columns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized void softmax(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(softmaxFunction, rows, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized void softmaxInPlace(CUdeviceptr data, int rows, int columns) { softmax(data, data, rows, columns); }
    static synchronized void softmaxBackward(CUdeviceptr softmaxOutput, CUdeviceptr gradient, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(softmaxBackwardFunction, rows, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(softmaxOutput), Pointer.to(gradient), Pointer.to(output));
    }
    static synchronized void addBias(CUdeviceptr data, CUdeviceptr bias, int rows, int columns) {
        ensureLoaded(); launch(addBiasFunction, rows * columns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(data), Pointer.to(bias));
    }
    static synchronized void sumRows(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(sumRowsFunction, rows, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized void copyHead(CUdeviceptr src, CUdeviceptr dst, int rows, int headColumns, int outputColumns, int offset) {
        ensureLoaded(); launch(copyHeadFunction, rows * headColumns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{headColumns}), Pointer.to(new int[]{outputColumns}), Pointer.to(new int[]{offset}), Pointer.to(src), Pointer.to(dst));
    }
    static synchronized void extractHead(CUdeviceptr src, CUdeviceptr dst, int rows, int headColumns, int outputColumns, int offset) {
        ensureLoaded(); launch(extractHeadFunction, rows * headColumns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{headColumns}), Pointer.to(new int[]{outputColumns}), Pointer.to(new int[]{offset}), Pointer.to(src), Pointer.to(dst));
    }
    static synchronized void sumColumns(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(sumColumnsFunction, columns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized void scale(CUdeviceptr data, int size, float scalar) {
        ensureLoaded(); launch(scaleFunction, size, Pointer.to(new int[]{size}), Pointer.to(new float[]{scalar}), Pointer.to(data));
    }
    static synchronized void add(CUdeviceptr a, CUdeviceptr b, int n) { binary(a, b, n, 0); }
    static synchronized void subtract(CUdeviceptr a, CUdeviceptr b, int n) { binary(a, b, n, 1); }
    static synchronized void multiply(CUdeviceptr a, CUdeviceptr b, int n) { binary(a, b, n, 2); }
    static synchronized void sqrt(CUdeviceptr d, int n) { unary(d, n, 0); }
    static synchronized void exp(CUdeviceptr d, int n) { unary(d, n, 1); }
    static synchronized void log(CUdeviceptr d, int n) { unary(d, n, 2); }
    static synchronized void geluForward(CUdeviceptr input, CUdeviceptr output, int n) {
        ensureLoaded(); launch(geluForwardFunction, n, Pointer.to(new int[]{n}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized void geluBackward(CUdeviceptr input, CUdeviceptr gradient, CUdeviceptr output, int n) {
        ensureLoaded(); launch(geluBackwardFunction, n, Pointer.to(new int[]{n}), Pointer.to(input), Pointer.to(gradient), Pointer.to(output));
    }
    static synchronized void adamStep(CUdeviceptr parameter, CUdeviceptr gradient, CUdeviceptr first, CUdeviceptr second, int n, float lr, float beta1, float beta2, float eps, float corr1, float corr2) {
        ensureLoaded(); launch(adamStepFunction, n, Pointer.to(new int[]{n}), Pointer.to(new float[]{lr}), Pointer.to(new float[]{beta1}), Pointer.to(new float[]{beta2}), Pointer.to(new float[]{eps}), Pointer.to(new float[]{corr1}), Pointer.to(new float[]{corr2}), Pointer.to(parameter), Pointer.to(gradient), Pointer.to(first), Pointer.to(second));
    }
    static synchronized void crossEntropyForward(CUdeviceptr logits, CUdeviceptr targets, CUdeviceptr losses, int rows, int cols) {
        ensureLoaded(); launch(crossEntropyForwardFunction, rows, Pointer.to(new int[]{rows}), Pointer.to(new int[]{cols}), Pointer.to(logits), Pointer.to(targets), Pointer.to(losses));
    }
    static synchronized void crossEntropyBackward(CUdeviceptr logits, CUdeviceptr targets, CUdeviceptr gradient, int rows, int cols) {
        ensureLoaded(); launch(crossEntropyBackwardFunction, rows * cols, Pointer.to(new int[]{rows}), Pointer.to(new int[]{cols}), Pointer.to(logits), Pointer.to(targets), Pointer.to(gradient));
    }
    static synchronized void zero(CUdeviceptr data, int n) {
        ensureLoaded(); launch(zeroFunction, n, Pointer.to(new int[]{n}), Pointer.to(data));
    }
    static synchronized void copyRows(CUdeviceptr src, CUdeviceptr dst, int rows, int cols) {
        ensureLoaded(); launch(copyRowsFunction, rows * cols, Pointer.to(new int[]{rows}), Pointer.to(new int[]{cols}), Pointer.to(src), Pointer.to(dst));
    }
    static synchronized void copyRow(CUdeviceptr src, CUdeviceptr dst, int cols, int sourceRow, int destinationRow) {
        ensureLoaded(); launch(copyRowFunction, cols, Pointer.to(new int[]{cols}), Pointer.to(new int[]{sourceRow}), Pointer.to(new int[]{destinationRow}), Pointer.to(src), Pointer.to(dst));
    }

    static synchronized void copySegment(CUdeviceptr src, CUdeviceptr dst, int count, int sourceOffset, int destinationOffset) {
        ensureLoaded(); launch(copySegmentFunction, count, Pointer.to(new int[]{count}), Pointer.to(new int[]{sourceOffset}), Pointer.to(new int[]{destinationOffset}), Pointer.to(src), Pointer.to(dst));
    }

    static synchronized void extractColumns(CUdeviceptr src, CUdeviceptr dst, int rows, int sourceCols, int count, int sourceOffset) {
        ensureLoaded(); launch(extractColumnsFunction, rows * count,
                Pointer.to(new int[]{rows}), Pointer.to(new int[]{sourceCols}), Pointer.to(new int[]{count}),
                Pointer.to(new int[]{sourceOffset}), Pointer.to(src), Pointer.to(dst));
    }

    static synchronized void insertColumns(CUdeviceptr src, CUdeviceptr dst, int rows, int destinationCols, int count, int destinationOffset) {
        ensureLoaded(); launch(insertColumnsFunction, rows * count,
                Pointer.to(new int[]{rows}), Pointer.to(new int[]{destinationCols}), Pointer.to(new int[]{count}),
                Pointer.to(new int[]{destinationOffset}), Pointer.to(src), Pointer.to(dst));
    }
    static synchronized void embeddingGather(CUdeviceptr ids, CUdeviceptr weights, CUdeviceptr output, int tokens, int dim) {
        ensureLoaded(); launch(embeddingGatherFunction, tokens * dim, Pointer.to(new int[]{tokens}), Pointer.to(new int[]{dim}), Pointer.to(ids), Pointer.to(weights), Pointer.to(output));
    }
    static synchronized void embeddingScatterAdd(CUdeviceptr ids, CUdeviceptr gradient, CUdeviceptr output, int tokens, int dim, int vocab) {
        ensureLoaded(); launch(embeddingScatterAddFunction, vocab * dim, Pointer.to(new int[]{tokens}), Pointer.to(new int[]{dim}), Pointer.to(new int[]{vocab}), Pointer.to(ids), Pointer.to(gradient), Pointer.to(output));
    }

    static synchronized void layerNormLinear(CUdeviceptr input, CUdeviceptr gamma, CUdeviceptr beta,
                                               CUdeviceptr weights, CUdeviceptr bias, CUdeviceptr output,
                                               int inputSize, int outputSize, float epsilon) {
        ensureLoaded();
        if (outputSize > 256) {
            throw new IllegalArgumentException("Fused LayerNorm/Linear currently supports at most 256 output features");
        }
        launchSingleBlock(layerNormLinearFunction,
                Pointer.to(input), Pointer.to(gamma), Pointer.to(beta),
                Pointer.to(weights), Pointer.to(bias), Pointer.to(output),
                Pointer.to(new int[]{inputSize}), Pointer.to(new int[]{outputSize}), Pointer.to(new float[]{epsilon}));
    }

    static synchronized void layerNormForward(CUdeviceptr input, CUdeviceptr gamma, CUdeviceptr beta, CUdeviceptr output, int rows, int cols, float epsilon) {
        ensureLoaded(); launch(layerNormForwardFunction, rows * cols, Pointer.to(new int[]{rows}), Pointer.to(new int[]{cols}), Pointer.to(new float[]{epsilon}), Pointer.to(input), Pointer.to(gamma), Pointer.to(beta), Pointer.to(output));
    }
    static synchronized void layerNormBackward(CUdeviceptr input, CUdeviceptr gradient, CUdeviceptr gamma, CUdeviceptr output, int rows, int cols, float epsilon) {
        ensureLoaded(); launch(layerNormBackwardFunction, rows * cols, Pointer.to(new int[]{rows}), Pointer.to(new int[]{cols}), Pointer.to(new float[]{epsilon}), Pointer.to(input), Pointer.to(gradient), Pointer.to(gamma), Pointer.to(output));
    }
    static synchronized void layerNormParamGrad(CUdeviceptr input, CUdeviceptr gradient, CUdeviceptr gammaGradient, CUdeviceptr betaGradient, int rows, int cols) {
        ensureLoaded(); launch(layerNormParamGradFunction, cols, Pointer.to(new int[]{rows}), Pointer.to(new int[]{cols}), Pointer.to(input), Pointer.to(gradient), Pointer.to(gammaGradient), Pointer.to(betaGradient));
    }

    private static void binary(CUdeviceptr a, CUdeviceptr b, int n, int operation) {
        ensureLoaded(); launch(binaryFunction, n, Pointer.to(new int[]{n}), Pointer.to(a), Pointer.to(b), Pointer.to(new int[]{operation}));
    }
    private static void unary(CUdeviceptr data, int n, int operation) {
        ensureLoaded(); launch(unaryFunction, n, Pointer.to(new int[]{n}), Pointer.to(data), Pointer.to(new int[]{operation}));
    }
    static synchronized boolean isAsynchronousExecution() {
        return asynchronous;
    }

    static synchronized void beginAsynchronousExecution() {
        if (asynchronous) {
            throw new IllegalStateException("CUDA asynchronous execution is already active");
        }
        CudaContext.get();
        asynchronous = true;
    }

    static synchronized void endAsynchronousExecution() {
        if (!asynchronous) {
            return;
        }
        try {
            JCudaDriver.cuCtxSynchronize();
        } finally {
            asynchronous = false;
        }
    }

    private static void launchOne(CUfunction function, Pointer... parameters) {
        CudaContext.get();
        JCudaDriver.cuLaunchKernel(function, 1, 1, 1, 256, 1, 1, 0, null, Pointer.to(parameters), null);
        if (!asynchronous) {
            JCudaDriver.cuCtxSynchronize();
        }
    }

    private static void launch(CUfunction function, int n, Pointer... parameters) {
        CudaContext.get();
        int blockSize = 256, gridSize = (n + blockSize - 1) / blockSize;
        JCudaDriver.cuLaunchKernel(function, gridSize, 1, 1, blockSize, 1, 1, 0, null, Pointer.to(parameters), null);
        if (!asynchronous) {
            JCudaDriver.cuCtxSynchronize();
        }
    }

    private static void launchGrid(CUfunction function, int gridSize, Pointer... parameters) {
        CudaContext.get();
        JCudaDriver.cuLaunchKernel(function, gridSize, 1, 1, 256, 1, 1, 0, null, Pointer.to(parameters), null);
        if (!asynchronous) {
            JCudaDriver.cuCtxSynchronize();
        }
    }

    private static void launchSingleBlock(CUfunction function, Pointer... parameters) {
        CudaContext.get();
        JCudaDriver.cuLaunchKernel(function, 1, 1, 1, 256, 1, 1, 0, null, Pointer.to(parameters), null);
        if (!asynchronous) {
            JCudaDriver.cuCtxSynchronize();
        }
    }
    private static void ensureLoaded() {
        if (module != null) return;
        CudaContext.get();
        byte[] cubin;
        try (InputStream input = CudaKernels.class.getResourceAsStream("/cuda/CudaKernels.ptx")) {
            if (input == null) throw new IllegalStateException("CUDA kernel binary resource not found");
            cubin = input.readAllBytes();
        } catch (IOException e) {
            throw new IllegalStateException("Failed to read CUDA kernel binary", e);
        }
        module = new CUmodule();
        JCudaDriver.cuModuleLoadData(module, cubin);
        sampleLogitsFunction = getFunction("sample_logits");
        argmaxFunction = getFunction("argmax_rows");
        fusedCachedAttentionFunction = getFunction("fused_cached_attention");
        fusedQkvCachedAttentionFunction = getFunction("fused_qkv_cached_attention");
        fusedQkvCachedMultiHeadAttentionFunction = getFunction("fused_qkv_cached_multihead_attention");
        transposeFunction = getFunction("transpose");
        softmaxFunction = getFunction("softmax_rows");
        softmaxBackwardFunction = getFunction("softmax_backward");
        addBiasFunction = getFunction("add_bias");
        sumColumnsFunction = getFunction("sum_columns");
        sumRowsFunction = getFunction("sum_rows");
        copyHeadFunction = getFunction("copy_head");
        extractHeadFunction = getFunction("extract_head");
        scaleFunction = getFunction("scale");
        binaryFunction = getFunction("binary_op");
        unaryFunction = getFunction("unary_op");
        geluForwardFunction = getFunction("gelu_forward");
        geluBackwardFunction = getFunction("gelu_backward");
        zeroFunction = getFunction("zero");
        embeddingGatherFunction = getFunction("embedding_gather");
        embeddingScatterAddFunction = getFunction("embedding_scatter_add");
        copyRowsFunction = getFunction("copy_rows");
        copyRowFunction = getFunction("copy_row");
        copySegmentFunction = getFunction("copy_segment");
        extractColumnsFunction = getFunction("extract_columns");
        insertColumnsFunction = getFunction("insert_columns");
        layerNormForwardFunction = getFunction("layernorm_forward");
        layerNormLinearFunction = getFunction("layernorm_linear");
        layerNormBackwardFunction = getFunction("layernorm_backward");
        layerNormParamGradFunction = getFunction("layernorm_param_grad");
        crossEntropyForwardFunction = getFunction("cross_entropy_forward");
        crossEntropyBackwardFunction = getFunction("cross_entropy_backward");
        adamStepFunction = getFunction("adam_step");
    }
    private static CUfunction getFunction(String name) {
        CUfunction function = new CUfunction();
        JCudaDriver.cuModuleGetFunction(function, module, name);
        return function;
    }
}

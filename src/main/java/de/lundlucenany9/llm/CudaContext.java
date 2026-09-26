package de.lundlucenany9.llm;

import jcuda.driver.CUcontext;
import jcuda.driver.CUdevice;
import jcuda.driver.JCudaDriver;

final class CudaContext {

    private static CUcontext context;
    private static boolean initialized;

    private CudaContext() {
    }

    static synchronized CUcontext get() {
        if (!initialized) {
            JCudaDriver.setExceptionsEnabled(true);
            JCudaDriver.cuInit(0);

            CUdevice device = new CUdevice();
            JCudaDriver.cuDeviceGet(device, 0);

            context = new CUcontext();
            JCudaDriver.cuDevicePrimaryCtxRetain(context, device);
            JCudaDriver.cuCtxSetCurrent(context);
            initialized = true;
        }

        return context;
    }
}

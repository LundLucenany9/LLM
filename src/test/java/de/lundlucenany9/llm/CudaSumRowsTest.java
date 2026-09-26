package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaSumRowsTest {
 @Test void sumsEachRow(){Tensor x=new Tensor(2,3);float[]v={1,2,3,4,5,6};for(int i=0;i<v.length;i++)x.setFlat(v[i],i);try(CudaTensor cx=new CudaTensor(x);CudaTensor out=CudaTensor.allocate(2)){CudaKernels.sumRows(cx.rawDevicePointer(),out.rawDevicePointer(),2,3);Tensor y=out.toTensor();assertEquals(6f,y.getFlat(0),1e-6f);assertEquals(15f,y.getFlat(1),1e-6f);}}
}
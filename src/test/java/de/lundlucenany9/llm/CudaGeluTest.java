package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaGeluTest {
 @Test void forwardMatchesCpu(){Tensor x=matrix(-2,-.5f,0,1,2);try(CudaTensor cx=new CudaTensor(x);CudaTensor y=CudaGelu.forward(cx)){assertArrayEquals(flat(Gelu.forward(x)),flat(y),1e-5f);}}
 @Test void backwardMatchesCpu(){Tensor x=matrix(-2,-.5f,0,1,2),g=matrix(1,-2,3,4,-1);try(CudaTensor cx=new CudaTensor(x);CudaTensor cg=new CudaTensor(g);CudaTensor y=CudaGelu.backward(cx,cg)){assertArrayEquals(flat(Gelu.backward(x,g)),flat(y),1e-5f);}}
 static Tensor matrix(float...v){Tensor t=new Tensor(v.length);for(int i=0;i<v.length;i++)t.setFlat(v[i],i);return t;}
 static float[] flat(Tensor t){float[] a=new float[t.size()];for(int i=0;i<a.length;i++)a[i]=t.getFlat(i);return a;}
 static float[] flat(CudaTensor t){return flat(t.toTensor());}
}
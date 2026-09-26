package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaCrossEntropyLossTest {
 @Test void forwardMatchesCpu(){Tensor x=m(2,3,1,2,3,2,1,0);int[] targets={2,0};try(CudaTensor cx=new CudaTensor(x)){assertEquals(CrossEntropyLoss.forward(x,targets),CudaCrossEntropyLoss.forward(cx,targets),1e-6f);}}
 @Test void backwardMatchesCpu(){Tensor x=m(2,3,1,2,3,2,1,0);int[] targets={2,0};try(CudaTensor cx=new CudaTensor(x);CudaTensor g=CudaCrossEntropyLoss.backward(cx,targets)){assertArrayEquals(flat(CrossEntropyLoss.backward(x,targets)),flat(g),1e-6f);}}
 static Tensor m(int r,int c,float...v){Tensor t=new Tensor(r,c);for(int i=0;i<v.length;i++)t.setFlat(v[i],i);return t;} static float[] flat(Tensor t){float[]a=new float[t.size()];for(int i=0;i<a.length;i++)a[i]=t.getFlat(i);return a;}
 static float[] flat(CudaTensor t){return flat(t.toTensor());}
}
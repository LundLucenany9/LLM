package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaSGDTest {
 @Test void updatesParameters(){Tensor p=m(1,3,1,2,3),g=m(1,3,.5f,-1,2);try(CudaTensor cp=new CudaTensor(p);CudaTensor cg=new CudaTensor(g)){new CudaSGD(.1f).step(new CudaTensor[]{cp},new CudaTensor[]{cg});assertArrayEquals(new float[]{.95f,2.1f,2.8f},flat(cp),1e-6f);}}
 static Tensor m(int r,int c,float...v){Tensor t=new Tensor(r,c);for(int i=0;i<v.length;i++)t.setFlat(v[i],i);return t;} static float[] flat(CudaTensor t){Tensor x=t.toTensor();float[]a=new float[x.size()];for(int i=0;i<a.length;i++)a[i]=x.getFlat(i);return a;}
}
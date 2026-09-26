package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaPositionalEncodingTest {
 @Test void forwardMatchesCpu(){PositionalEncoding p=new PositionalEncoding(4,8);Tensor x=matrix(3,4);try(CudaPositionalEncoding gpu=new CudaPositionalEncoding(p);CudaTensor cx=new CudaTensor(x);CudaTensor y=gpu.forward(cx)){assertArrayEquals(flat(p.forward(x)),flat(y),1e-5f);}}
 @Test void backwardMatchesCpu(){PositionalEncoding p=new PositionalEncoding(4,8);Tensor x=matrix(3,4),g=matrix(1,2,3,4,4,3,2,1,0,-1,-2,-3);try(CudaPositionalEncoding gpu=new CudaPositionalEncoding(p);CudaTensor cx=new CudaTensor(x);CudaTensor cg=new CudaTensor(g);CudaTensor y=gpu.backward(cg)){assertArrayEquals(flat(p.backward(g)),flat(y),1e-5f);}}
 static Tensor matrix(int r,int c){Tensor t=new Tensor(r,c);for(int i=0;i<t.size();i++)t.setFlat(i+1,i);return t;}
 static Tensor matrix(float...v){Tensor t=new Tensor(v.length);for(int i=0;i<v.length;i++)t.setFlat(v[i],i);return t;}
 static float[] flat(Tensor t){float[] a=new float[t.size()];for(int i=0;i<a.length;i++)a[i]=t.getFlat(i);return a;}
 static float[] flat(CudaTensor t){return flat(t.toTensor());}
}
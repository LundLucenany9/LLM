package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaLayerNormTest {
 @Test void forwardMatchesCpu() {
  LayerNorm cpu=new LayerNorm(3);
  try(CudaLayerNorm gpu=new CudaLayerNorm(cpu); CudaTensor x=new CudaTensor(matrix(2,3,1,2,3,4,5,6)); CudaTensor y=gpu.forward(x)){
   assertArrayEquals(flat(cpu.forward(x.toTensor())),flat(y),1e-5f);
  }
 }
 @Test void backwardMatchesCpu() {
  LayerNorm cpu=new LayerNorm(3);
  Tensor x=matrix(2,3,1,2,3,4,5,7), g=matrix(2,3,1,-2,3,4,0,-1);
  Tensor expected=cpu.backward(x,g);
  try(CudaLayerNorm gpu=new CudaLayerNorm(cpu); CudaTensor cx=new CudaTensor(x); CudaTensor cg=new CudaTensor(g); CudaTensor actual=gpu.backward(cx,cg)){
   assertArrayEquals(flat(expected),flat(actual),1e-5f);
   assertArrayEquals(flat(cpu.getGammaGradient()),flat(gpu.getGammaGradient()),1e-5f);
   assertArrayEquals(flat(cpu.getBetaGradient()),flat(gpu.getBetaGradient()),1e-5f);
  }
 }
 @Test void fusedLayerNormLinearMatchesReference() {
  LayerNorm cpuNorm = new LayerNorm(4);
  Linear cpuLinear = new Linear(4, 5);
  Tensor input = matrix(1,4,1,2,4,7);

  Tensor expected = cpuLinear.forward(cpuNorm.forward(input));

  try (CudaLayerNorm norm = new CudaLayerNorm(cpuNorm);
       CudaLinear linear = new CudaLinear(cpuLinear);
       CudaTensor x = new CudaTensor(input);
       CudaTensor actual = CudaTensor.allocate(1,5)) {
    norm.forwardLinearInto(x, linear, actual);
    assertArrayEquals(flat(expected), flat(actual), 1e-5f);
  }
 }

 static Tensor matrix(int r,int c,float...v){Tensor t=new Tensor(r,c);for(int i=0;i<v.length;i++)t.setFlat(v[i],i);return t;}
 static float[] flat(Tensor t){float[] a=new float[t.size()];for(int i=0;i<a.length;i++)a[i]=t.getFlat(i);return a;}
 static float[] flat(CudaTensor t){return flat(t.toTensor());}
}

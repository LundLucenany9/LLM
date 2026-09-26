package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaFeedForwardNetworkTest {
 @Test void forwardMatchesCpu(){FeedForwardNetwork cpu=new FeedForwardNetwork(3,5);Tensor x=m(2,3,1,2,3,4,5,6);try(CudaFeedForwardNetwork gpu=new CudaFeedForwardNetwork(cpu);CudaTensor cx=new CudaTensor(x);CudaTensor y=gpu.forward(cx)){assertArrayEquals(flat(cpu.forward(x)),flat(y),2e-5f);}}
 @Test void backwardMatchesCpu(){FeedForwardNetwork cpu=new FeedForwardNetwork(3,5);Tensor x=m(2,3,1,2,3,4,5,6),g=m(2,3,1,-2,3,4,0,-1);Tensor expected=cpu.backward(x,g);Tensor[] expectedGradients=cpu.getParameterGradients();try(CudaFeedForwardNetwork gpu=new CudaFeedForwardNetwork(cpu);CudaTensor cx=new CudaTensor(x);CudaTensor cg=new CudaTensor(g);CudaTensor y=gpu.backward(cx,cg)){assertArrayEquals(flat(expected),flat(y),2e-5f);CudaTensor[] actualGradients=gpu.getParameterGradients();for(int i=0;i<expectedGradients.length;i++){assertArrayEquals(flat(expectedGradients[i]),flat(actualGradients[i]),2e-5f);}}}
 static Tensor m(int r,int c,float...v){Tensor t=new Tensor(r,c);for(int i=0;i<v.length;i++)t.setFlat(v[i],i);return t;} static float[] flat(Tensor t){float[]a=new float[t.size()];for(int i=0;i<a.length;i++)a[i]=t.getFlat(i);return a;} static float[] flat(CudaTensor t){return flat(t.toTensor());}
}
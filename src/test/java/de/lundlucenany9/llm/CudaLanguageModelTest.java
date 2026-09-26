package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaLanguageModelTest {
 @Test void forwardMatchesCpu(){LanguageModel cpu=new LanguageModel(8,4,2,6,1,8);int[] tokens={0,1,2};try(CudaLanguageModel gpu=new CudaLanguageModel(cpu);CudaTensor y=gpu.forward(tokens)){assertArrayEquals(flat(cpu.forward(tokens)),flat(y),1e-5f);}}
 @Test void backwardMatchesCpu(){LanguageModel cpu=new LanguageModel(8,4,2,6,1,8);int[] tokens={0,1,2};Tensor g=new Tensor(3,8);g.fill(.1f);Tensor expected=cpu.backward(tokens,g);try(CudaLanguageModel gpu=new CudaLanguageModel(cpu);CudaTensor cg=new CudaTensor(g);CudaTensor y=gpu.backward(tokens,cg)){assertArrayEquals(flat(expected),flat(y),1e-5f);}}
 @Test void cachedForwardMatchesFullForwardForEachPosition(){LanguageModel cpu=new LanguageModel(8,4,2,6,1,8);int[] tokens={0,1,2,3};try(CudaLanguageModel gpu=new CudaLanguageModel(cpu)){gpu.startGenerationCache();for(int position=0;position<tokens.length;position++){try(CudaTensor cached=gpu.forwardNextToken(tokens[position],position);CudaTensor full=gpu.forward(java.util.Arrays.copyOf(tokens,position+1))){Tensor expected=full.toTensor();for(int token=0;token<8;token++){assertEquals(expected.get(position,token),cached.toTensor().get(0,token),1e-4f);}}}gpu.clearGenerationCache();}}
 static float[] flat(Tensor t){float[]a=new float[t.size()];for(int i=0;i<a.length;i++)a[i]=t.getFlat(i);return a;} static float[] flat(CudaTensor t){return flat(t.toTensor());}
}
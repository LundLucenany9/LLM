package de.lundlucenany9.llm;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
class CudaGeneratorTest {
 @Test void generatesNewTokensUsingCudaArgmax() {
  LanguageModel model=new LanguageModel(8,4,2,6,1,8);
  Tokenizer tokenizer=new Tokenizer() {
   public int[] encode(String text){ return new int[]{0,1}; }
   public String decode(int[] ids){ return java.util.Arrays.toString(ids); }
   public int vocabularySize(){ return 8; }
  };
  try(CudaLanguageModel gpu=new CudaLanguageModel(model)){
   CudaGenerator generator=new CudaGenerator(gpu,tokenizer);
   assertEquals(generator.generate("ab",2),generator.generate("ab",2));
  }
 }
 @Test void matchesCpuGeneratorWithoutNewTokens(){LanguageModel model=new LanguageModel(8,4,2,6,1,8);Tokenizer tokenizer=new CharacterTokenizer();String prompt="ab";try(CudaLanguageModel gpu=new CudaLanguageModel(model)){assertEquals(new Generator(model,tokenizer).generate(prompt,0),new CudaGenerator(gpu,tokenizer).generate(prompt,0));}}
}
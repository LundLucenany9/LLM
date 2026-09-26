package de.lundlucenany9.llm;

public interface Tokenizer {

    int[] encode(String text);

    String decode(int[] tokenIds);

    int vocabularySize();
}

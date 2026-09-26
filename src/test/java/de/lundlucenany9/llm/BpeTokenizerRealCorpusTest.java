package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BpeTokenizerRealCorpusTest {

    @Test
    void roundTripsRepresentativeMultilingualTextWithTrainedVocabulary() throws Exception {
        String corpus = Files.readString(
                Path.of("src/test/resources/bpe-benchmark-corpus.txt"),
                StandardCharsets.UTF_8
        );
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of(corpus), 8_000);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        String text = "<bos>Hello, Welt! Grüße — how are you? 你好 世界. <user>42</user><eos>";

        assertEquals(text, tokenizer.decode(tokenizer.encode(text)));
        assertEquals(8_000, tokenizer.vocabularySize());
    }

    @Test
    void preservesSpecialTokensBetweenNormalText() {
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of("hello world"), 300);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);

        int[] encoded = tokenizer.encode("hello<user>world</user>");

        assertEquals("hello<user>world</user>", tokenizer.decode(encoded));
        assertTrue(java.util.Arrays.stream(encoded).anyMatch(id -> id == 2));
        assertTrue(java.util.Arrays.stream(encoded).anyMatch(id -> id == 3));
    }
}

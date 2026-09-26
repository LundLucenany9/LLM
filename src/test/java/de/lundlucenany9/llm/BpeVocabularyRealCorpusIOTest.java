package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertIterableEquals;

class BpeVocabularyRealCorpusIOTest {

    @TempDir
    Path tempDirectory;

    @Test
    void realVocabularySurvivesSaveLoadAndStillTokenizes() throws Exception {
        String corpus = Files.readString(
                Path.of("src/test/resources/bpe-benchmark-corpus.txt"),
                StandardCharsets.UTF_8
        );
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of(corpus), 8_000);

        Path file = tempDirectory.resolve("vocabulary.bpe");
        BpeVocabularyIO.save(vocabulary, file);
        BpeVocabulary loaded = BpeVocabularyIO.load(file);

        assertEquals(vocabulary.size(), loaded.size());
        assertIterableEquals(vocabulary.tokens(), loaded.tokens());
        assertIterableEquals(vocabulary.merges(), loaded.merges());

        String text = "<bos>Hello, Welt! Grüße — how are you? 你好 世界.<eos>";
        BpeTokenizer originalTokenizer = new BpeTokenizer(vocabulary);
        BpeTokenizer loadedTokenizer = new BpeTokenizer(loaded);

        assertEquals(text, originalTokenizer.decode(originalTokenizer.encode(text)));
        assertEquals(text, loadedTokenizer.decode(loadedTokenizer.encode(text)));
        assertEquals(
                java.util.Arrays.toString(originalTokenizer.encode(text)),
                java.util.Arrays.toString(loadedTokenizer.encode(text))
        );
    }
}

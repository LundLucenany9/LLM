package de.lundlucenany9.llm;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertTrue;

class BpeTrainerBenchmarkTest {

    private static final List<String> SOURCES = List.of(
            "faust.txt",
            "faust2.txt",
            "leiden.txt",
            "taugenichts.txt",
            "tell.txt",
            "raeuber.txt",
            "pride.txt",
            "two-cities.txt",
            "wonderland.txt",
            "sherlock.txt",
            "tom-sawyer.txt",
            "time_machine.txt"
    );

    @Test
    void benchmarkTraining() throws IOException {
        Path resourceDirectory = Path.of("src/test/resources");
        Path benchmarkCorpus = resourceDirectory.resolve("bpe-benchmark-corpus.txt");

        StringBuilder corpus = new StringBuilder();
        for (String source : SOURCES) {
            String text = normalizeWhitespace(Files.readString(
                    resourceDirectory.resolve(source), StandardCharsets.UTF_8
            ).replace("\r\n", "\n").replace('\r', '\n'));
            corpus.append(cleanGutenbergText(text)).append('\n');
        }
        Files.writeString(benchmarkCorpus, corpus, StandardCharsets.UTF_8);

        long corpusBytes = Files.size(benchmarkCorpus);
        long start = System.nanoTime();
        BpeVocabulary vocabulary = new BpeTrainer().train(List.of(corpus.toString()), 8_000);
        long elapsedNanos = System.nanoTime() - start;

        assertTrue(vocabulary.size() <= 8_000);
        System.out.printf(
                "BPE benchmark: %.3f s, corpus=%.2f MiB, vocabulary=%d, merges=%d%n",
                elapsedNanos / 1_000_000_000.0,
                corpusBytes / (1024.0 * 1024.0),
                vocabulary.size(),
                vocabulary.merges().size()
        );
    }

    private static String normalizeWhitespace(String text) {
        StringBuilder normalized = new StringBuilder(text.length());
        for (int offset = 0; offset < text.length();) {
            int codePoint = text.codePointAt(offset);
            if (Character.isWhitespace(codePoint) && codePoint > 0x7F) {
                normalized.append(' ');
            } else {
                normalized.appendCodePoint(codePoint);
            }
            offset += Character.charCount(codePoint);
        }
        return normalized.toString();
    }

    private static String cleanGutenbergText(String text) {
        int start = text.indexOf("*** START OF");
        if (start >= 0) {
            start = text.indexOf('\n', start);
            if (start >= 0) {
                text = text.substring(start + 1);
            }
        }

        int end = text.indexOf("*** END OF");
        if (end >= 0) {
            text = text.substring(0, end);
        }

        return text.strip();
    }
}

package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class BpeVocabularyIOTest {

    @TempDir
    Path tempDirectory;

    @Test
    void savesAndLoadsVocabulary() throws IOException {
        BpeVocabulary vocabulary = new BpeVocabulary(
                List.of(
                        "<bos>", "<eos>", "<user>", "</user>", "<assistant>", "</assistant>",
                        "a", "b", "ab", "ä"
                ),
                List.of(new BpeMerge(6, 7, 8))
        );

        Path file = tempDirectory.resolve("vocabulary.bpe");
        BpeVocabularyIO.save(vocabulary, file);

        BpeVocabulary loaded = BpeVocabularyIO.load(file);

        assertEquals(vocabulary.tokens(), loaded.tokens());
        assertEquals(vocabulary.merges(), loaded.merges());
    }

    @Test
    void preservesUtf8Tokens() throws IOException {
        BpeVocabulary vocabulary = new BpeVocabulary(
                List.of(
                        "<bos>", "<eos>", "<user>", "</user>", "<assistant>", "</assistant>",
                        "ä", "😀"
                ),
                List.of()
        );

        Path file = tempDirectory.resolve("vocabulary.bpe");
        BpeVocabularyIO.save(vocabulary, file);

        BpeVocabulary loaded = BpeVocabularyIO.load(file);

        assertEquals("ä", loaded.token(6));
        assertEquals("😀", loaded.token(7));
    }

    @Test
    void rejectsInvalidMagic() throws IOException {
        Path file = tempDirectory.resolve("invalid.bpe");
        Files.write(file, new byte[]{'X', 'X', 'X', 'X', 1, 0, 0, 0, 6});

        assertThrows(IOException.class, () -> BpeVocabularyIO.load(file));
    }

    @Test
    void rejectsUnsupportedVersion() throws IOException {
        Path file = tempDirectory.resolve("invalid-version.bpe");
        Files.write(file, new byte[]{'B', 'P', 'V', '1', 2, 0, 0, 0, 6});

        assertThrows(IOException.class, () -> BpeVocabularyIO.load(file));
    }

    @Test
    void rejectsInvalidSpecialTokens() throws IOException {
        BpeVocabulary vocabulary = new BpeVocabulary(
                List.of(
                        "<bos>", "<eos>", "<user>", "</user>", "<assistant>", "</assistant>",
                        "a"
                ),
                List.of()
        );

        Path file = tempDirectory.resolve("invalid-special.bpe");
        BpeVocabularyIO.save(vocabulary, file);

        byte[] data = Files.readAllBytes(file);
        data[13] = 'x';
        Files.write(file, data);

        assertThrows(IOException.class, () -> BpeVocabularyIO.load(file));
    }

    @Test
    void rejectsTrailingData() throws IOException {
        BpeVocabulary vocabulary = new BpeVocabulary(
                List.of(
                        "<bos>", "<eos>", "<user>", "</user>", "<assistant>", "</assistant>",
                        "a"
                ),
                List.of()
        );

        Path file = tempDirectory.resolve("trailing-data.bpe");
        BpeVocabularyIO.save(vocabulary, file);
        Files.write(file, new byte[]{42}, java.nio.file.StandardOpenOption.APPEND);

        assertThrows(IOException.class, () -> BpeVocabularyIO.load(file));
    }
}

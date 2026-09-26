package de.lundlucenany9.llm;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

public final class BpeVocabularyIO {

    private static final int MAGIC = 0x42505631; // BPV1
    private static final int VERSION = 1;
    private static final int SPECIAL_TOKEN_COUNT = 6;
    private static final List<String> SPECIAL_TOKENS = List.of(
            "<bos>", "<eos>", "<user>", "</user>", "<assistant>", "</assistant>"
    );

    private BpeVocabularyIO() {
    }

    public static void save(BpeVocabulary vocabulary, Path path) throws IOException {
        if (vocabulary == null || path == null) {
            throw new IllegalArgumentException("Vocabulary and path must not be null");
        }
        validateSpecialTokens(vocabulary);

        try (DataOutputStream output = new DataOutputStream(
                new BufferedOutputStream(Files.newOutputStream(path)))) {
            output.writeInt(MAGIC);
            output.writeByte(VERSION);
            output.writeInt(vocabulary.size());

            for (String token : vocabulary.tokens()) {
                byte[] bytes = token.getBytes(StandardCharsets.UTF_8);
                output.writeInt(bytes.length);
                output.write(bytes);
            }

            List<BpeMerge> merges = vocabulary.merges();
            output.writeInt(merges.size());
            for (BpeMerge merge : merges) {
                output.writeInt(merge.leftTokenId());
                output.writeInt(merge.rightTokenId());
                output.writeInt(merge.mergedTokenId());
            }
        }
    }

    public static BpeVocabulary load(Path path) throws IOException {
        if (path == null) {
            throw new IllegalArgumentException("Path must not be null");
        }

        try (DataInputStream input = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(path)))) {
            if (input.readInt() != MAGIC) {
                throw new IOException("Invalid BPE vocabulary magic");
            }
            if (input.readUnsignedByte() != VERSION) {
                throw new IOException("Unsupported BPE vocabulary version");
            }

            int vocabularySize = input.readInt();
            if (vocabularySize < SPECIAL_TOKEN_COUNT) {
                throw new IOException("Vocabulary is missing special tokens");
            }

            List<String> tokens = new java.util.ArrayList<>(vocabularySize);
            for (int i = 0; i < vocabularySize; i++) {
                int tokenLength = input.readInt();
                if (tokenLength <= 0 || tokenLength > 100_000_000) {
                    throw new IOException("Invalid token length: " + tokenLength);
                }

                byte[] bytes = input.readNBytes(tokenLength);
                if (bytes.length != tokenLength) {
                    throw new EOFException("Unexpected end of BPE vocabulary");
                }

                tokens.add(new String(bytes, StandardCharsets.UTF_8));
            }

            validateSpecialTokens(tokens);

            int mergeCount = input.readInt();
            if (mergeCount < 0) {
                throw new IOException("Invalid merge count: " + mergeCount);
            }

            List<BpeMerge> merges = new java.util.ArrayList<>(mergeCount);
            for (int i = 0; i < mergeCount; i++) {
                merges.add(new BpeMerge(
                        input.readInt(),
                        input.readInt(),
                        input.readInt()
                ));
            }

            if (input.read() != -1) {
                throw new IOException("Unexpected data after BPE vocabulary");
            }

            try {
                return new BpeVocabulary(tokens, merges);
            } catch (IllegalArgumentException exception) {
                throw new IOException("Invalid BPE vocabulary", exception);
            }
        }
    }

    private static void validateSpecialTokens(BpeVocabulary vocabulary) throws IOException {
        validateSpecialTokens(vocabulary.tokens());
    }

    private static void validateSpecialTokens(List<String> tokens) throws IOException {
        for (int i = 0; i < SPECIAL_TOKEN_COUNT; i++) {
            if (!SPECIAL_TOKENS.get(i).equals(tokens.get(i))) {
                throw new IOException("Invalid special token at ID " + i);
            }
        }
    }
}

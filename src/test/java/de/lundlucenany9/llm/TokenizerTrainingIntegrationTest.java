package de.lundlucenany9.llm;

import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertTrue;

class TokenizerTrainingIntegrationTest {

    @Test
    void trainsLanguageModelOnBpeTokenizedCorpus() throws Exception {
        String corpus = Files.readString(
                Path.of("src/test/resources/bpe-benchmark-corpus.txt"),
                StandardCharsets.UTF_8
        );
        corpus = corpus.substring(0, Math.min(corpus.length(), 4_000));

        BpeVocabulary vocabulary = new BpeTrainer().train(List.of(corpus), 300);
        BpeTokenizer tokenizer = new BpeTokenizer(vocabulary);
        int[] tokens = tokenizer.encode(corpus);

        LanguageModel model = new LanguageModel(
                vocabulary.size(),
                16,
                2,
                32,
                1,
                32
        );

        DataLoader dataLoader = new DataLoader(tokens, 32, 4, true);
        Trainer trainer = new Trainer(model, dataLoader, new Adam(0.001f));

        float initialLoss = trainer.trainEpoch();
        float finalLoss = trainer.trainEpoch();

        assertTrue(finalLoss < initialLoss,
                "Loss did not decrease: " + initialLoss + " -> " + finalLoss);
    }
}

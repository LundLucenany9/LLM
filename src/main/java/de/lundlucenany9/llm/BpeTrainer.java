package de.lundlucenany9.llm;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.NavigableSet;
import java.util.TreeMap;
import java.util.TreeSet;

public final class BpeTrainer {

    static final List<String> SPECIAL_TOKENS = List.of(
            "<bos>", "<eos>", "<user>", "</user>", "<assistant>", "</assistant>"
    );

    static final int BASE_VOCABULARY_SIZE = SPECIAL_TOKENS.size() + BpeByteTokens.COUNT;

    public BpeVocabulary train(List<String> corpus, int targetVocabularySize) {
        if (corpus == null || corpus.isEmpty()) {
            throw new IllegalArgumentException("Corpus must not be null or empty");
        }
        if (targetVocabularySize < BASE_VOCABULARY_SIZE) {
            throw new IllegalArgumentException(
                    "Target vocabulary size must be at least " + BASE_VOCABULARY_SIZE
            );
        }

        List<String> tokens = new ArrayList<>(BASE_VOCABULARY_SIZE);
        Map<String, Integer> tokenIds = new LinkedHashMap<>();
        initializeBaseVocabulary(tokens, tokenIds);

        List<List<Integer>> sequences = new ArrayList<>();
        initializeCorpus(corpus, tokens, tokenIds, sequences);
        PairCounter pairCounter = new PairCounter(sequences);

        List<BpeMerge> merges = new ArrayList<>();
        while (tokens.size() < targetVocabularySize) {
            Pair bestPair = pairCounter.mostFrequentPair();
            if (bestPair == null) {
                break;
            }

            String mergedToken = tokens.get(bestPair.left()) + tokens.get(bestPair.right());
            Integer existingTokenId = tokenIds.get(mergedToken);
            int mergedTokenId;
            if (existingTokenId != null) {
                mergedTokenId = existingTokenId;
            } else {
                mergedTokenId = tokens.size();
                tokens.add(mergedToken);
                tokenIds.put(mergedToken, mergedTokenId);
            }

            merges.add(new BpeMerge(bestPair.left(), bestPair.right(), mergedTokenId));
            pairCounter.merge(bestPair, mergedTokenId);
        }

        return new BpeVocabulary(tokens, merges);
    }

    private void initializeBaseVocabulary(List<String> tokens, Map<String, Integer> tokenIds) {
        for (String specialToken : SPECIAL_TOKENS) {
            tokenIds.put(specialToken, tokens.size());
            tokens.add(specialToken);
        }
        for (int value = 0; value < BpeByteTokens.COUNT; value++) {
            String token = BpeByteTokens.token(value);
            tokenIds.put(token, tokens.size());
            tokens.add(token);
        }
    }

    private void initializeCorpus(
            List<String> corpus,
            List<String> tokens,
            Map<String, Integer> tokenIds,
            List<List<Integer>> sequences
    ) {
        for (String text : corpus) {
            if (text == null) {
                throw new IllegalArgumentException("Corpus must not contain null entries");
            }
            int offset = 0;
            while (offset < text.length()) {
                String specialToken = findSpecialTokenAt(text, offset);
                if (specialToken != null) {
                    sequences.add(List.of(tokenIds.get(specialToken)));
                    offset += specialToken.length();
                    continue;
                }

                int codePoint = text.codePointAt(offset);
                int charCount = Character.charCount(codePoint);
                if (Character.isWhitespace(codePoint)) {
                    sequences.add(List.of(byteSequenceId(
                            new String(Character.toChars(codePoint)), tokens, tokenIds
                    )));
                    offset += charCount;
                    continue;
                }

                List<Integer> sequence = new ArrayList<>();
                while (offset < text.length()) {
                    if (findSpecialTokenAt(text, offset) != null) {
                        break;
                    }
                    int currentCodePoint = text.codePointAt(offset);
                    if (Character.isWhitespace(currentCodePoint)) {
                        break;
                    }
                    sequence.addAll(utf8ByteSequence(
                            new String(Character.toChars(currentCodePoint)), tokens, tokenIds
                    ));
                    offset += Character.charCount(currentCodePoint);
                }
                if (!sequence.isEmpty()) {
                    sequences.add(sequence);
                }
            }
        }
    }

    private int byteSequenceId(String text, List<String> tokens, Map<String, Integer> tokenIds) {
        List<Integer> sequence = utf8ByteSequence(text, tokens, tokenIds);
        if (sequence.size() != 1) {
            throw new IllegalStateException("Whitespace code point must encode to one byte");
        }
        return sequence.get(0);
    }

    private List<Integer> utf8ByteSequence(
            String text,
            List<String> tokens,
            Map<String, Integer> tokenIds
    ) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        List<Integer> result = new ArrayList<>(bytes.length);
        for (byte value : bytes) {
            result.add(tokenIds.get(BpeByteTokens.token(value & 0xFF)));
        }
        return result;
    }

    private String findSpecialTokenAt(String text, int offset) {
        for (String specialToken : SPECIAL_TOKENS) {
            if (text.startsWith(specialToken, offset)) {
                return specialToken;
            }
        }
        return null;
    }

    private static final class PairCounter {
        private static final Comparator<Node> NODE_ORDER = Comparator
                .comparingInt((Node node) -> node.sequenceIndex)
                .thenComparingInt(node -> node.position);
        private static final Comparator<Pair> PAIR_ORDER = Comparator
                .comparingInt(Pair::left)
                .thenComparingInt(Pair::right);

        private final Map<Pair, PairState> states = new HashMap<>();
        private final TreeMap<Integer, NavigableSet<Pair>> pairsByFrequency = new TreeMap<>();

        private PairCounter(List<List<Integer>> sequences) {
            for (int sequenceIndex = 0; sequenceIndex < sequences.size(); sequenceIndex++) {
                List<Integer> sequence = sequences.get(sequenceIndex);
                Node previous = null;
                for (int position = 0; position < sequence.size(); position++) {
                    Node node = new Node(sequence.get(position), sequenceIndex, position);
                    if (previous != null) {
                        previous.next = node;
                        node.previous = previous;
                        addOccurrence(new Pair(previous.token, node.token), previous);
                    }
                    previous = node;
                }
            }
        }

        private Pair mostFrequentPair() {
            if (pairsByFrequency.isEmpty()) {
                return null;
            }
            return pairsByFrequency.lastEntry().getValue().first();
        }

        private void merge(Pair pair, int mergedTokenId) {
            PairState state = states.get(pair);
            if (state == null) {
                return;
            }

            while (!state.nodes.isEmpty()) {
                Node left = state.nodes.first();
                if (!left.active || left.next == null
                        || left.token != pair.left() || left.next.token != pair.right()) {
                    removeOccurrence(pair, left);
                    continue;
                }

                Node right = left.next;
                Node previous = left.previous;
                Node next = right.next;

                removeOccurrence(pair, left);
                if (previous != null) {
                    removeOccurrence(new Pair(previous.token, left.token), previous);
                }
                if (next != null) {
                    removeOccurrence(new Pair(right.token, next.token), right);
                }

                left.token = mergedTokenId;
                left.next = next;
                if (next != null) {
                    next.previous = left;
                }
                right.active = false;
                right.previous = null;
                right.next = null;

                if (previous != null) {
                    addOccurrence(new Pair(previous.token, left.token), previous);
                }
                if (next != null) {
                    addOccurrence(new Pair(left.token, next.token), left);
                }
            }
        }

        private void addOccurrence(Pair pair, Node node) {
            PairState state = states.computeIfAbsent(pair, ignored -> new PairState());
            if (!state.nodes.add(node)) {
                return;
            }
            if (state.frequency > 0) {
                removeFromFrequencyBucket(pair, state.frequency);
            }
            state.frequency++;
            addToFrequencyBucket(pair, state.frequency);
        }

        private void removeOccurrence(Pair pair, Node node) {
            PairState state = states.get(pair);
            if (state == null || !state.nodes.remove(node)) {
                return;
            }
            removeFromFrequencyBucket(pair, state.frequency);
            state.frequency--;
            if (state.frequency == 0) {
                states.remove(pair);
            } else {
                addToFrequencyBucket(pair, state.frequency);
            }
        }

        private void addToFrequencyBucket(Pair pair, int frequency) {
            pairsByFrequency
                    .computeIfAbsent(frequency, ignored -> new TreeSet<>(PAIR_ORDER))
                    .add(pair);
        }

        private void removeFromFrequencyBucket(Pair pair, int frequency) {
            NavigableSet<Pair> bucket = pairsByFrequency.get(frequency);
            if (bucket == null) {
                return;
            }
            bucket.remove(pair);
            if (bucket.isEmpty()) {
                pairsByFrequency.remove(frequency);
            }
        }

        private static final class PairState {
            private final TreeSet<Node> nodes = new TreeSet<>(NODE_ORDER);
            private int frequency;
        }

        private static final class Node {
            private int token;
            private final int sequenceIndex;
            private final int position;
            private Node previous;
            private Node next;
            private boolean active = true;

            private Node(int token, int sequenceIndex, int position) {
                this.token = token;
                this.sequenceIndex = sequenceIndex;
                this.position = position;
            }
        }
    }

    private record Pair(int left, int right) {
    }
}

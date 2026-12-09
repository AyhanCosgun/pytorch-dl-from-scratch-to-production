def build_vocabulary(corpus):
    """
    Builds a vocabulary from a corpus of sentences.
    """

    words = set()

    for sentence in corpus:
        words.update(sentence.split())

    vocabulary = {"<pad>": 0, "<unk>": 1}
    for index, word in enumerate(sorted(words, key=str.lower), start=2):
        vocabulary[word] = index

    return vocabulary


def encode(vocabulary, sentence):
    """
    Encodes a sentence into a list of token IDs based on the given vocabulary.
    """
    unk_id = vocabulary["<unk>"]
    return [vocabulary.get(word.lower(), unk_id) for word in sentence.split()]


def decode(vocabulary, ids):
    """
    Decodes a list of token IDs back into a sentence
    using the given vocabulary.
    """
    id_word_vocab = {index: word for word, index in vocabulary.items()}
    word_list = [id_word_vocab.get(id, "<unk>") for id in ids]
    return " ".join(word_list)


def main():
    """
    Tests the build_vocabulary, encode, and decode functions."""

    corpus = [
        "the cat sat on the mat",
        "the dog sat on the log",
        ]

    vocabulary = build_vocabulary(corpus)
    print(f"Vocabulary size: {len(vocabulary)}")

    sentence1 = "the cat sat on the mat"
    encoded = encode(vocabulary, sentence1)
    print(f"Encoded: {encoded}")

    decoded = decode(vocabulary, encoded)
    print(f"Decoded: {decoded}")

    sentence2 = "The bird flies"
    print(f"With unknown words: {encode(vocabulary, sentence2)}")


if __name__ == "__main__":
    main()

from transformers import pipeline


def main():
    """
    Loads a pretrained model and its tokenizer,
    runs it on a few sentences
    and prints the predicted label and score for each.
    """

    # classifier = pipeline("sentiment-analysis")

    # print(classifier.model.name_or_path)

    model_name = (
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

    classifier = pipeline(
        task="sentiment-analysis",
        model=model_name,
        )

    sentences = [
        "I loved this movie, it was fantastic!",
        "This is the worst thing I have ever seen."
    ]

    results = classifier(sentences)

    # print(results)

    for sentence, result in zip(sentences, results):
        print(
            f'"{sentence}" -> '
            f'{result["label"]} ({result["score"]:.2f})'
        )


if __name__ == "__main__":
    main()

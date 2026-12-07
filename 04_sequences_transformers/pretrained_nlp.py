from transformers import pipeline


def main():
    """
    Loads a pretrained model and its tokenizer,
    runs it on a few sentences
    and prints the predicted label and score for each.
    """

    model_name = (
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

    classifier = pipeline(
        task="sentiment-analysis",
        local_files_only=True,
        model=model_name,
        )

    # classifier = pipeline("sentiment-analysis")

    # print(classifier.model.name_or_path)

    sentences = [
        "This film was filmed in Anatolia.",
        "This film was filmed in Greece.",
        "This film was filmed in a village.",
        "This film was filmed in France.",
        "This film was filmed in Germany.",
        "This film was filmed in Eastern Turkey.",
        "This film was filmed in Afghanistan.",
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

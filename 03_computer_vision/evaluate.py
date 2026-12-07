import torch
import torchvision
from pathlib import Path
from torch.utils.data import DataLoader
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnn import CNN


def build_confusion_matrix(targets: "torch.Tensor",
                           predictions: "torch.Tensor",
                           num_classes: int) -> "torch.Tensor":
    """
    Builds a confusion matrix from the given targets and predictions.
    """
    confusion_matrix = torch.zeros((num_classes, num_classes),
                                   dtype=torch.int64)

    for true_label, predicted_label in zip(targets, predictions):
        confusion_matrix[true_label, predicted_label] += 1

    return confusion_matrix


def main():
    """
    Loads a locally trained model and evaluates it on the test set.
    Computes the confusion matrix and per-class accuracy.
    Prints the shape of the confusion matrix and the per-class accuracy.
    """

    torch.manual_seed(42)

    data_path = Path(__file__).resolve().parent.parent / "data"
    toTensor = torchvision.transforms.ToTensor()

    test_dataset = torchvision.datasets.FashionMNIST(
        root=data_path,
        train=False,
        download=True,
        transform=toTensor
    )

    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model_path = Path(__file__).resolve().parent / "cnn.pth"
    model = CNN()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            all_targets.append(labels)
            logits = model(images)
            predictions = logits.argmax(dim=1)
            all_predictions.append(predictions)

    num_classes = len(test_dataset.classes)
    confusion_matrix = build_confusion_matrix(
        targets=torch.cat(all_targets),
        predictions=torch.cat(all_predictions),
        num_classes=num_classes
    )

    class_correct = confusion_matrix.diagonal()
    class_total = confusion_matrix.sum(dim=1)
    class_accuracy = class_correct / class_total
    overall_accuracy = class_correct.sum().float() / confusion_matrix.sum()

    print(f"Confusion matrix shape: {confusion_matrix.shape}")
    print("Per-class accuracy:")
    for class_index, accuracy in enumerate(class_accuracy):
        print(f"  class {class_index}: {accuracy:.2f}")
    print(f"Overall accuracy: {overall_accuracy:.2f}")


if __name__ == "__main__":
    main()

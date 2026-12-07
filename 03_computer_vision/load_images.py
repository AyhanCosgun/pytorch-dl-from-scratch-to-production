import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    """
    Loads the FashionMNIST dataset using torchvision.datasets,
    applies a ToTensor transform, and prints:
        • the number of training and test samples,
        • the shape of a single image,
        • the number of classes.
    """

    torch.manual_seed(42)

    toTensor = transforms.ToTensor()

    data_path = Path(__file__).resolve().parent.parent / "data"
    train_dataset = datasets.FashionMNIST(
        root=data_path,
        train=True,
        download=True,
        transform=toTensor
    )

    test_dataset = datasets.FashionMNIST(
        root=data_path,
        train=False,
        download=True,
        transform=toTensor
    )

    first_image, first_label = train_dataset[0]

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Image shape: {first_image.shape}")
    print(f"Number of classes: {len(train_dataset.classes)}")

    figure, axes = plt.subplots(3, 5, figsize=(12, 9))

    for i, ax in enumerate(axes.flat):
        image, label = train_dataset[i]
        ax.imshow(image.squeeze(0), cmap="gray")
        ax.set_title(f"Label: {label} \n({train_dataset.classes[label]})")
        ax.axis("off")

    figure.tight_layout()
    plt.savefig("fashion_mnist_samples.png", bbox_inches="tight", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()

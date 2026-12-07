from torchvision import transforms, datasets
import torch.nn as nn
from pathlib import Path
import torch


def main():
    """
    Takes a FashionMNIST image of shape (1, 28, 28),
    adds a batch dimension,
    applies a convolution layer of 4 filters of size 2x2,
    and then a pooling layer of size 2x2,
    and prints:
        • the shape of a input image,
        • the shape of the image after a convolution layer,
        • the shape of the image after a pooling layer.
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

    first_image, first_label = train_dataset[0]

    batch_sized_image = first_image.unsqueeze(0)

    conv_layer = nn.Conv2d(
        in_channels=1,
        out_channels=4,
        kernel_size=3,
        padding=0
    )

    pool_layer = nn.MaxPool2d(kernel_size=2)

    conv_output = conv_layer(batch_sized_image)
    pool_output = pool_layer(conv_output)

    print(f"Input shape : {batch_sized_image.shape}")
    print(f"After conv : {conv_output.shape}")
    print(f"After pool : {pool_output.shape}")


if __name__ == "__main__":
    main()

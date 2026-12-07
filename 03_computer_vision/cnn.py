import torch
import torch.nn as nn
from torchvision import transforms, datasets
from pathlib import Path
from torch.utils.data import DataLoader


class CNN(nn.Module):
    def __init__(self):
        """
        Initializes the CNN with two blocks of convolutional layers followed by
        ReLU activations and max pooling, and a final fully connected head.
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=32 * 5 * 5, out_features=10)
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        Defines the forward pass of the CNN."""
        featured_result = self.features(x)
        logits = self.classifier(featured_result)
        return logits


def one_epoch(model: nn.Module,
              loader: DataLoader,
              loss_fn: nn.Module,
              optimizer: torch.optim.Optimizer) -> float:
    """
    Performs optimization steps for one epoch
    on the given model using the provided data and loss function.
    Returns the average loss over the epoch.
    """

    total_loss = 0.0
    for images, labels in loader:
        optimizer.zero_grad()
        predictions = model(images)
        loss = loss_fn(predictions, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    """
    Creates an instance of the CNN, trains it on
    FashionMNIST and print the accuracy on the test set.
    """

    torch.manual_seed(42)

    num_epochs = 5
    batch_size = 128

    # Loading the FashionMNIST dataset

    data_path = Path(__file__).resolve().parent.parent / "data"
    toTensor = transforms.ToTensor()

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

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256,
                             shuffle=False)

    model = CNN()

    loss_fn = nn.CrossEntropyLoss()
    # optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    # Using Adam optimizer for better convergence
    # due to experimental results in practice
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Training loop
    model.train()
    for epoch in range(num_epochs):
        avg_loss = one_epoch(model, train_loader, loss_fn, optimizer)
        print(f"Epoch {epoch + 1} | train loss: {avg_loss:.4f}")

    # Evaluation on the test set
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            logits = model(images)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        print(f"Test accuracy: {correct / total:.2f}")

    torch.save(model.state_dict(), "cnn.pth")


if __name__ == "__main__":
    main()

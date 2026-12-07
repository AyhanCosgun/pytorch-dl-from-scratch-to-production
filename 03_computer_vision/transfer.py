import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from pathlib import Path
from torch.utils.data import DataLoader, Dataset, Subset


def one_epoch(model: nn.Module,
              loader: DataLoader,
              loss_fn: nn.Module,
              optimizer: torch.optim.Optimizer) -> float:
    """
    Performs optimization steps for one epoch
    on the given model using the provided data and loss function.
    Returns the average loss over the epoch.
    """

    model.eval()
    model.fc.train()

    total_loss = 0.0
    total_samples = 0
    for images, labels in loader:
        optimizer.zero_grad()
        predictions = model(images)
        loss = loss_fn(predictions, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def make_random_subset(dataset: Dataset,
                       subset_size: int, seed: int = 42) -> Subset:
    """
    Creates a random subset of the given dataset with the specified size.
    The random selection is reproducible using the provided seed.
    """
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size]
    return Subset(dataset, indices.tolist())


def main():
    """
    Loads pretrained ResNet18, replace its head,
    and train it on CIFAR-10.
    """

    torch.manual_seed(42)

    # Loading the pretrained ResNet18 model
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    print("Loaded pretrained resnet18")

    # Freeze all parameters in the model
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Replace the final fully connected layer with a new one
    # for the number of classes (10) in CIFAR-10
    model.fc = nn.Linear(model.fc.in_features, 10)
    print("Frozen feature extractor, training new head (10 classes)")

    # Transformations for the CIFAR-10 dataset to be compatible with ResNet18
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    # Loading the CIFAR-10 train and test datasets
    data_path = Path(__file__).resolve().parent.parent / "cifar-10"

    full_train_dataset = datasets.CIFAR10(
        root=data_path,
        train=True,
        download=True,
        transform=transform
    )

    full_test_dataset = datasets.CIFAR10(
        root=data_path,
        train=False,
        download=True,
        transform=transform
    )

    # Select a reproducible but random subset of the training dataset
    train_subset_size = 5000
    test_subset_size = 2000

    train_dataset = make_random_subset(full_train_dataset,
                                       train_subset_size, seed=42)
    test_dataset = make_random_subset(full_test_dataset,
                                      test_subset_size, seed=42)

    # Mini-batch loaders for training and testing
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False
    )

    loss_fn = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

    # Training the head
    num_epochs = 2
    for epoch in range(num_epochs):
        train_avg_loss = one_epoch(model, train_loader, loss_fn, optimizer)
        print(f"Epoch {epoch + 1} | train loss: {train_avg_loss:.4f}")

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

        print(f"Validation accuracy: {correct / total:.2f}")


if __name__ == "__main__":
    main()

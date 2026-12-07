import sys
from pathlib import Path

import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlp import MLP
from train_step import one_step


def build_random_dataset(num_samples: int = 100):
    """
    Builds a simple random two-class dataset (two Gaussian blobs).
    """

    class_0 = torch.randn(num_samples, 2) + torch.tensor([-1.5, 0.0])
    class_1 = torch.randn(num_samples, 2) + torch.tensor([1.5, 0.0])

    return class_0, class_1


def train_val_stratify_split(class_0, class_1, val_ratio=0.2):
    """
    Given two classes of data, this function splits the data
    into training and validation sets
    while maintaining the class distribution (stratified split).
    """

    training_size_0 = int((1 - val_ratio) * class_0.size(0))
    val_size_0 = class_0.size(0) - training_size_0
    training_size_1 = int((1 - val_ratio) * class_1.size(0))
    val_size_1 = class_1.size(0) - training_size_1

    # First shuffle to separate the training and validation sets
    shuffled_class_0 = class_0[torch.randperm(class_0.size(0))]
    shuffled_class_1 = class_1[torch.randperm(class_1.size(0))]

    X_train = torch.cat((shuffled_class_0[:training_size_0],
                         shuffled_class_1[:training_size_1]), dim=0)
    y_train = torch.cat((torch.zeros(training_size_0, dtype=torch.long),
                         torch.ones(training_size_1, dtype=torch.long)), dim=0)

    X_val = torch.cat((shuffled_class_0[training_size_0:],
                       shuffled_class_1[training_size_1:]), dim=0)
    y_val = torch.cat((torch.zeros(val_size_0, dtype=torch.long),
                       torch.ones(val_size_1, dtype=torch.long)), dim=0)

    # Second shuffle to mix the data of class_0 and class_1
    train_shuffle = torch.randperm(len(X_train))
    X_train, y_train = X_train[train_shuffle], y_train[train_shuffle]

    return X_train, y_train, X_val, y_val


def main() -> None:
    """
    Main function to test the one_step function.
    """
    torch.manual_seed(42)

    data_samples_size = 1000
    num_epochs = 100

    class_0, class_1 = build_random_dataset(num_samples=data_samples_size)

    X_train, y_train, X_val, y_val = train_val_stratify_split(
        class_0, class_1, val_ratio=0.2)

    model = MLP(2, 128, 2)

    loss_fn = nn.CrossEntropyLoss()

    # Define an optimizer (Stochastic Gradient Descent)
    # The learning rate is set to 0.05 by trial and error
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    # training loop
    model.train()
    for epoch in range(num_epochs):
        loss_value = one_step(model, X_train, y_train, loss_fn, optimizer)

        if epoch % 20 == 0 or epoch == num_epochs - 1:
            print(f"Epoch {epoch} | loss: {loss_value:.4f}")

    model.eval()
    with torch.no_grad():
        # The raw output of the model (logits-log of odds) is computed
        logits = model(X_val)
        # Logits are converted to predictions
        # by taking the index of the maximum value along the class dimension
        predictions = logits.argmax(dim=1)
        # The accuracy is the mean of the correct predictions
        # (false, true, true, false, ... , true).float() is
        # tensor([0., 1., 1., 0., ..., 1.])
        accuracy = (predictions == y_val).float().mean().item()
        print(f"Validation accuracy: {accuracy:.2f}")


if __name__ == "__main__":
    main()

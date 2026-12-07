import sys
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_step import one_step


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int):
        """
        Initializes the MLP with the specified number of input,
        hidden and output features with a dropout layer.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            #nn.Dropout(p=0.5),
            nn.Linear(hidden, out_features)
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        Defines the forward pass of the MLP.
        """
        return self.net(x)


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


class BlobDataset(Dataset):
    """
    A custom dataset subclass of torch.utils.data.Dataset
    for the two-class blob dataset.
    """

    def __init__(self, X, y):
        """
        Initializes the BlobDataset with the given sample and label sets.
        """
        self.X = X
        self.y = y

    def __len__(self):
        """
        Returns the number of samples in the dataset.
        """
        return len(self.X)

    def __getitem__(self, index):
        """
        Returns the sample and label at the given index.
        """
        return self.X[index], self.y[index]


def add_label_noise(y_train, noise_rate=0.2):
    """
    Adds label noise to the training labels
    in oreder to simulate an overfitting scenario."""

    y_noisy = y_train.clone()

    n_samples = len(y_noisy)
    n_noisy = int(n_samples * noise_rate)

    indices = torch.randperm(n_samples)[:n_noisy]

    # Exchange of labels: 0 -> 1, 1 -> 0
    y_noisy[indices] = 1 - y_noisy[indices]

    return y_noisy


def main() -> None:
    """
    Main function to test the one_step function.
    """
    torch.manual_seed(42)

    # sample_size_per_class = 100
    num_epochs = 500

    # class_0, class_1 = build_random_dataset(num_samples=sample_size_per_class)

    # X_train, y_train, X_val, y_val = train_val_stratify_split(
    #     class_0, class_1, val_ratio=0.2)

    class_0, class_1 = build_random_dataset(num_samples=100)
    X_train, y_train, X_val, y_val = train_val_stratify_split(
        class_0, class_1, val_ratio=0.2)

    # Add label noise to the training labels
    # in order to see the effect of dropout and weight decay
    y_train = add_label_noise(y_train, noise_rate=0.2)

    dataset_train = BlobDataset(X_train, y_train)

    loader = DataLoader(dataset_train, batch_size=16, shuffle=True)
    print(f"Batches per epoch: {len(loader)}")

    model = MLP(2, 128, 2)

    loss_fn = nn.CrossEntropyLoss()

    # Define an optimizer (Stochastic Gradient Descent)
    # The learning rate is set to 0.01 by trial and error
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # training loop
    model.train()
    for epoch in range(num_epochs):
        for X_batch, y_batch in loader:
            one_step(model, X_batch, y_batch, loss_fn, optimizer)

    model.eval()
    with torch.no_grad():
        logits_train = model(X_train)
        pred_train = logits_train.argmax(dim=1)
        final_train_accuracy = (pred_train == y_train).float().mean().item()
    print(f"Final train accuracy: {final_train_accuracy:.2f}")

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
        print(f"Final validation accuracy: {accuracy:.2f}")


if __name__ == "__main__":
    main()

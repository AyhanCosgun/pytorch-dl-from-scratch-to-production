import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class SequenceClassifier(nn.Module):
    """
    A simple sequence classifier that uses an embedding layer,
    an LSTM layer, and a linear classifier.
    """
    def __init__(self, vocab_size: int,
                 embedding_dim: int, hidden_size: int, num_classes: int):
        """
        Initializes the SequenceClassifier model.
        Args:
            vocab_size: size of the vocabulary
            embedding_dim: dimension of the embedding vectors
            hidden_size: number of features in the hidden state of the LSTM
            num_classes: number of output classes for classification
        """
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, token_ids):
        """
        Defines the forward pass of the SequenceClassifier.
        """
        embedded = self.embedding(token_ids)
        output, (h_n, c_n) = self.lstm(embedded)
        last_hidden = h_n[-1]
        logits = self.classifier(last_hidden)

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
    for sequences, labels in loader:
        optimizer.zero_grad()
        logits = model(sequences)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def generate_dataset(num_samples: int, seq_len=6):
    """
    Generates sequences that contain a given "positive" token are class 1,
    the others class 0
    """
    positive_token = 2
    neutral_tokens = torch.tensor([3, 4, 5, 6, 7, 8])

    sequences = []
    labels = []

    for i in range(num_samples):
        indices = torch.randint(0, len(neutral_tokens), (seq_len,))
        sequence = neutral_tokens[indices]

        if i % 2 == 0:
            position = torch.randint(0, seq_len, ())
            sequence[position] = positive_token
            label = 1
        else:
            label = 0

        sequences.append(sequence)
        labels.append(label)

    shuffled_indices = torch.randperm(num_samples)
    sequences = torch.stack(sequences)[shuffled_indices]
    labels = torch.tensor(labels)[shuffled_indices]

    return sequences, labels


def main():
    """
    Main function to test a SequenceClassifier model
    trained on  a tiny binary text-classification toy task.
    """
    torch.manual_seed(42)

    train_size = 1000
    test_size = 500
    seq_len = 6

    train_sequences, train_labels = generate_dataset(train_size, seq_len)

    test_sequences, test_labels = generate_dataset(test_size, seq_len)

    train_set = TensorDataset(train_sequences, train_labels)
    test_set = TensorDataset(test_sequences, test_labels)

    train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    vocab_size = 9
    embedding_dim = 16
    hidden_size = 32
    model = SequenceClassifier(vocab_size,
                               embedding_dim, hidden_size, 2)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    num_epochs = 25

    model.train()
    for epoch in range(num_epochs):
        avg_loss = one_epoch(model, train_loader, loss_fn, optimizer)
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | loss: {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for sequences, labels in test_loader:
            logits = model(sequences)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += sequences.size(0)

        print(f"Accuracy: {(correct / total):.2f}")


if __name__ == "__main__":
    main()

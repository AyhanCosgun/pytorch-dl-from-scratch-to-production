import sys
from pathlib import Path

import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlp import MLP


def one_step(model: nn.Module, x: torch.Tensor,
             y: torch.Tensor, loss_fn: nn.Module,
             optimizer: torch.optim.Optimizer) -> float:
    """
    Performs exactly one optimization step
    on the given model using the provided data and loss function.
    """

    # 1. compute the predictions (forward)
    predictions = model(x)

    # 2. compute the loss
    loss = loss_fn(predictions, y)

    # 3. reset the gradients
    optimizer.zero_grad()

    # 4. back-propagate the loss
    loss.backward()

    # 5. update the weights
    optimizer.step()

    return loss.item()


def main() -> None:
    """
    Main function to test the one_step function.
    """
    torch.manual_seed(42)

    model = MLP(1, 8, 3)

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(model.parameters())

    x = torch.tensor([[1.0], [2.0], [3.0]])
    y = torch.tensor([2, 0, 1])

    model.train()
    loss_value1 = one_step(model, x, y, loss_fn, optimizer)
    loss_value2 = one_step(model, x, y, loss_fn, optimizer)

    print(f"Loss before step 1: {loss_value1}")
    print(f"Loss before step 2: {loss_value2}")
    decreased = loss_value2 < loss_value1
    print(f"Loss decreased: {decreased}")


if __name__ == "__main__":
    main()

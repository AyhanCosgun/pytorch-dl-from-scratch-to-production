import torch


def gradient_at(value: float) -> float:
    """Compute the derivative of 3*x**2 + 2*x + 1 at value."""

    x = torch.tensor(value, dtype=torch.float32, requires_grad=True)
    y = 3 * x**2 + 2 * x + 1
    y.backward()
    return x.grad.item()


def main() -> None:
    """Compares the autograd's derivative with the analytical derivative."""

    value = 3.0
    computed = gradient_at(value)
    analytical = 6 * value + 2
    match = abs(computed - analytical) < 1e-6

    print(f"f'({value:g}) computed by autograd: {computed}")
    print(f"f'({value:g}) analytical (6x+2): {analytical}")
    print(f"Match: {match}")


if __name__ == "__main__":
    main()

import torch


def describe(x: "torch.Tensor") -> None:
    """Prints the values, shape, dimensions, dtype, and device of a tensor."""

    print("Values:")
    print(x)
    print(f"Shape: {x.shape}")
    print(f"Dimensions: {x.ndim}")
    print(f"Dtype: {x.dtype}")
    print(f"Device: {x.device}")


def main():
    """Creates a tensor and describes it."""
    describe(torch.tensor([[1, 2, 3], [4, 5, 6]]))


if __name__ == "__main__":
    main()

import torch


def describe(x: "torch.Tensor") -> None:
    """Prints the values, shape, dimensions, dtype, and device of a tensor."""

    print("Values:")
    print(x)
    print(f"Shape: {x.shape}")
    print(f"Dimensions: {x.ndim}")
    print(f"Dtype: {x.dtype}")
    print(f"Device: {x.device}")

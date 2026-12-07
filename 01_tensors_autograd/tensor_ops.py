import torch


def operations(a: "torch.Tensor",
               b: "torch.Tensor") -> tuple:
    """Returns sum, matrix product of given tensors a and b,
    and mean of a, and row-shaped a."""
    try:
        sum_ab = a + b
    except RuntimeError as error:
        raise AssertionError(
            "a and b cannot be added with broadcasting"
        ) from error

    try:
        product = a @ b
    except RuntimeError as error:
        raise AssertionError(
            "a and b have incompatible shapes for matmul"
        ) from error

    mean_a = a.mean()
    row_a = a.reshape(1, -1)
    return sum_ab, product, mean_a, row_a

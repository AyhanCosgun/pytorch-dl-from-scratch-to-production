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


def main() -> None:
    """Demonstrates the tensor operations."""

    # addition incompatible examples
    # a = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    # b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

    # matmul incompatible examples
    # a = torch.tensor([
    #     [1.0, 2.0, 3.0],
    #     [4.0, 5.0, 6.0]
    # ])

    # b = torch.tensor([
    #     [7.0, 8.0, 9.0],
    #     [1.0, 2.0, 3.0]
    # ])

    # examples not suitable for mean
    # a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    # a = torch.tensor([[1, 2], [3, 4]])
    # b = torch.tensor([[1, 0], [0, 1]])

    # # examples fit for all operations
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

    try:
        sum_ab, product, mean_a, row_a = operations(a, b)
    except Exception as e:
        print(f"An error occurred: {e}")
        return

    print("Sum:")
    print(sum_ab)
    print("Matmul:")
    print(product)
    print(f"Mean of a: {mean_a.item()}")
    print(f"Reshaped a: {row_a}")


if __name__ == "__main__":
    main()

import torch


def build_layer(input_size: int, output_size: int,
                fixed_weights: torch.Tensor = None,
                fixed_bias: torch.Tensor = None) -> "torch.nn.Module":
    """
    Builds and returns a linear layer
    with the specified input and output sizes.
    fixed_weights and fixed_bias can be provided
    to set the weights and bias of the layer.
    """

    layer = torch.nn.Linear(input_size, output_size)

    if fixed_weights is not None:
        with torch.no_grad():
            layer.weight.copy_(fixed_weights)
    if fixed_bias is not None:
        with torch.no_grad():
            layer.bias.copy_(fixed_bias)
    return layer


def neuron(x: "torch.Tensor") -> "torch.Tensor":
    """
    Returns the sigmoid activation of the input tensor x
    for a fixed linear neuron.
    """

    fixed_weights = torch.tensor([[0.1, 0.2, 0.3]])
    fixed_bias = torch.tensor([0.0])

    input_size = fixed_weights.shape[1]

    if x.ndim == 0:
        raise ValueError("Input must have at least one dimension.")

    if x.shape[-1] != input_size:
        raise ValueError(
            f"Expected {input_size} input features, "
            f"but input x has {x.shape[-1]}."
        )

    # Build the linear layer with fixed weights and bias
    layer = build_layer(input_size, output_size=1,
                        fixed_weights=fixed_weights,
                        fixed_bias=fixed_bias)

    with torch.no_grad():
        linear_transformation = layer(x)

        # Apply the sigmoid activation function
        non_linear_transformation = torch.sigmoid(linear_transformation)
    return non_linear_transformation


def main() -> None:
    """Print the input, fixed parameters, and neuron output."""

    x = torch.tensor([1.0, 2.0, 3.0])
    fixed_weights = torch.tensor([[0.1, 0.2, 0.3]])
    fixed_bias = torch.tensor([0.0])

    try:
        output = neuron(x)
    except ValueError as e:
        print(f"Error: {e}")
        return

    print(f"Input: {x}")
    print(f"Weights: {fixed_weights}")
    print(f"Bias: {fixed_bias}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()

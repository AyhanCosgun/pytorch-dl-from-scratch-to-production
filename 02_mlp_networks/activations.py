import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def activate(x: "torch.Tensor") -> dict:
    """
    Takes a tensor and returns a dictionary with the tensor passed through
    ReLU, sigmoid and tanh activations.
    """
    relu = nn.functional.relu(x)
    sigmoid = nn.functional.sigmoid(x)
    tanh = nn.functional.tanh(x)
    return {"relu": relu, "sigmoid": sigmoid, "tanh": tanh}


def main() -> None:
    """
    Main function to test the activate function.
    """

    torch.manual_seed(42)

    x = torch.tensor([-2.0, -0.5, 0, 0.5, 2.0])
    activations = activate(x)
    print("Input : ", x)
    print("ReLU : ", activations["relu"])
    print("Sigmoid : ", activations["sigmoid"])
    print("Tanh : ", activations["tanh"])

    # Activation curves plotting
    x_inputs = torch.linspace(-5, 5, 100, dtype=torch.float32)
    activations = activate(x_inputs)

    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.plot(x_inputs, activations["relu"], label="ReLU",
            linewidth=2.5, alpha=0.8)
    ax.plot(x_inputs, activations["sigmoid"], label="Sigmoid", linewidth=2.5,
            alpha=0.8)
    ax.plot(x_inputs, activations["tanh"], label="Tanh", linewidth=2.5,
            alpha=0.8)

    # Placing the coordinate axes through the origin.
    ax.spines["left"].set_position("zero")
    ax.spines["bottom"].set_position("zero")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_alpha(0.4)
    ax.spines["bottom"].set_alpha(0.4)

    ax.set_xticks(range(-5, 6))
    ax.grid(True, color="#cbd5e1", linewidth=0.7, alpha=0.3)
    ax.set_title("Activation Functions", pad=14)
    ax.legend(loc="upper left")

    fig.savefig("activation_curves.png", dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()

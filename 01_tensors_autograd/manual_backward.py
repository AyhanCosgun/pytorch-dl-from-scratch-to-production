import torch


def manual_grads(x: float, w: float, b: float) -> tuple:
    """Returns dy/dw and dy/db for y = (w*x + b)**2 by hand."""

    dy_dw = 2 * (w * x + b) * x
    dy_db = 2 * (w * x + b)
    return dy_dw, dy_db


def autograd_grads(x: float, w: float, b: float) -> tuple:
    """Returns dy/dw and dy/db for y = (w*x + b)**2 using autograd."""

    x = torch.tensor(x, dtype=torch.float32)
    w = torch.tensor(w, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(b, dtype=torch.float32, requires_grad=True)

    y = (w * x + b)**2
    y.backward()
    return w.grad.item(), b.grad.item()


def main() -> None:
    """Compares dy/dw and dy/db results
    calculated by hand with calculated by PyTorch autograd."""

    x = 2.0
    w = 3.0
    b = 1.0

    y = (w * x + b)**2
    manual_w, manual_b = manual_grads(x, w, b)
    auto_w, auto_b = autograd_grads(x, w, b)

    print(f"x={x} w={w} b={b} -> y={y}")
    print(f"Manual : dy/dw={manual_w} dy/db={manual_b}")
    print(f"Autograd : dy/dw={auto_w} dy/db={auto_b}")
    match = (
        abs(manual_w - auto_w) < 1e-6
        and abs(manual_b - auto_b) < 1e-6
    )
    print(f"Match: {match}")


if __name__ == "__main__":
    main()

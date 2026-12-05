import torch
import torch.nn.functional as F


def softplus(x: float) -> torch.Tensor:
    """
    Compute the softplus activation function using PyTorch.
    Args:
        x: Input value
    Returns:
        The softplus value: log(1 + e^x) as a torch.Tensor
    """
    x_tensor = torch.as_tensor(x, dtype=torch.float32)
    # For x > 0: x + log(1 + exp(-x)); for x <= 0: log(1 + exp(x))
    stable_val = torch.where(
        x_tensor > 0,
        x_tensor + torch.log1p(torch.exp(-x_tensor)),
        torch.log1p(torch.exp(x_tensor)),
    )
    return torch.round(stable_val, decimals=4)
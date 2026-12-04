import torch

def softsign(x: torch.Tensor) -> torch.Tensor:
    """
    Implements the Softsign activation function.

    Args:
        x (torch.Tensor): Input tensor

    Returns:
        torch.Tensor: The Softsign of the input
    """
    # Your code here
    result = x / (torch.abs(x) + torch.tensor(1, dtype = x.dtype, device = x.device))
    return torch.round(result, decimals=4)
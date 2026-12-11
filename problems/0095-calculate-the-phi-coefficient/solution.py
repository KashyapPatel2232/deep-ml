import torch

def phi_corr(x: list[int], y: list[int]) -> float:
    """
    Calculate the Phi coefficient between two binary variables using PyTorch.

    Args:
    x (list[int]): A list of binary values (0 or 1).
    y (list[int]): A list of binary values (0 or 1).

    Returns:
    float: The Phi coefficient rounded to 4 decimal places.
    """
    # Your code here
    x = torch.tensor(x, dtype = torch.float32)
    y = torch.tensor(y, dtype = torch.float32)
    denom = (torch.std(x, correction = 0) * torch.std(y, correction = 0))
    if denom == 0:
        return 0.0
    val = torch.mean((x - torch.mean(x))*(y - torch.mean(y))) / denom
    return round(val.item(),4)
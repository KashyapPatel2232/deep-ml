import torch

def bhattacharyya_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    """
    Calculate the Bhattacharyya distance between two probability distributions.
    
    Args:
        p: First probability distribution as a 1D tensor
        q: Second probability distribution as a 1D tensor
    
    Returns:
        The Bhattacharyya distance rounded to 4 decimal places.
        Returns 0.0 if inputs have different lengths or are empty.
    """
    if len(p) == 0 or len(q) == 0:
        return 0.0
    elif len(p) != len(q):
        return 0.0
    p = torch.tensor(p)
    q = torch.tensor(q)
    bc = torch.sum(torch.sqrt(p*q))
    bp = -torch.log(bc)
    return bp.item()
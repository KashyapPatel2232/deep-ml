import torch

def disorder(apples: torch.Tensor) -> torch.Tensor:
    """
    Compute the disorder in a basket of apples using Gini impurity.
    """
    if not isinstance(apples, torch.Tensor):
        apples = torch.tensor(apples)
        
    if apples.numel() == 0:
        return torch.tensor(0.0)
        
    _, counts = torch.unique(apples, return_counts=True)
    probs = counts.float() / apples.numel()
    gini = 1.0 - torch.sum(probs ** 2)
    return gini
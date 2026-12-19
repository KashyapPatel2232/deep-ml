import torch

def gini_impurity(y: torch.Tensor) -> float:
    """
    Calculate Gini Impurity for a tensor of class labels.

    :param y: 1D Tensor of class labels (integer type)
    :return: Gini Impurity rounded to three decimal places
    """
    y = torch.tensor(y)
    uniq = torch.unique(y)
    freq = torch.zeros_like(uniq)
    for i in range(len(y)):
        idx = torch.where(uniq == y[i])[0]
        freq[idx] += 1
    val = 1-torch.sum((freq / len(y))**2).item()
    return round(val,3)
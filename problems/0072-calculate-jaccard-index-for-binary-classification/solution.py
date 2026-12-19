import torch

def jaccard_index(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate the Jaccard Index for binary classification.

    Args:
        y_true: Binary tensor of true labels.
        y_pred: Binary tensor of predicted labels.

    Returns:
        Jaccard Index as a float rounded to 3 decimal places.
    """
    # Write your code here
    if torch.sum(y_pred) == 0 or torch.sum(y_true) == 0:
        return 0.0
    y_pred = torch.tensor(y_pred)
    y_true = torch.tensor(y_true)
    result = torch.sum(y_pred * y_true) / (torch.sum(y_pred + y_true) - torch.sum(y_pred * y_true))
    return round(result.item(), 3)

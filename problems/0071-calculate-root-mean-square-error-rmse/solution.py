import torch
import torch.nn.functional as F

def rmse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate Root Mean Square Error (RMSE) between actual and predicted values.

    Args:
        y_true: Tensor of actual values.
        y_pred: Tensor of predicted values.

    Returns:
        RMSE value rounded to three decimal places.
    """
    # Write your code here
    if y_true.shape != y_pred.shape:
        raise ValueError()
    if y_true.numel() == 0 or y_pred.numel() == 0:
        raise ValueError()

    y_true = y_true.float()
    y_pred = y_pred.float()
    rmse_val = torch.sqrt(F.mse_loss(y_pred, y_true))
    return round(rmse_val.item(), 3)
import torch

def dice_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate the Dice Score (Sørensen-Dice coefficient) for binary classification.

    Args:
        y_true: Binary tensor of true labels.
        y_pred: Binary tensor of predicted labels.

    Returns:
        Dice Score as a float rounded to 3 decimal places.
    """
    # Write your code here
    TP = 0
    FP = 0
    TN = 0
    FN = 0
    if torch.sum(y_true) == 0 or torch.sum(y_pred) ==0:
        return 0.0
    for i in range(len(y_pred)):
        if y_pred[i] == 1 and y_true[i] == 1:
            TP += 1
        elif y_pred[i] == 1 and y_true[i] == 0:
            FP +=1 
        elif y_pred[i] == 0 and y_true[i] == 1:
            FN += 1
        else:
            TN += 1
    res = 2 * TP / (2 * TP + FP + FN)
    return round(res, 3)
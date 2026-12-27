import numpy as np

def predict_logistic(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """
    Implements binary classification prediction using Logistic Regression.

    Args:
        X: Input feature matrix (shape: N x D)
        weights: Model weights (shape: D)
        bias: Model bias

    Returns:
        Binary predictions (0 or 1)
    """
    # Your code here
    linear = X @ weights + bias
    sigmoid_out = np.exp(linear) / (1 + np.exp(linear))
    out = np.zeros_like(sigmoid_out)
    return np.where(sigmoid_out >= 0.5, 1.0, out)
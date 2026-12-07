import numpy as np

def smoothquant(X: np.ndarray, W: np.ndarray, alpha: float = 0.5):
    """
    s_j = max|X_j|^alpha / max|W_j|^(1-alpha)
    X_smooth = X/s, W_smooth = W*s
    If denom 0 use 1e-8; if numerator 0 set s_j=1e-8.
    X: (T, in), W: (out, in)
    Returns s, X_smooth, W_smooth
    """
    # Your code here
    x_max = np.max(np.abs(X), axis = 0)
    w_max = np.max(np.abs(W), axis = 0)

    num = x_max ** alpha
    denom = np.maximum(w_max ** (1-alpha), 1e-8)

    s = np.where(num == 0, 1e-8, num / denom)
    
    X_smooth = X / s
    W_smooth = W * s
    return s, X_smooth, W_smooth

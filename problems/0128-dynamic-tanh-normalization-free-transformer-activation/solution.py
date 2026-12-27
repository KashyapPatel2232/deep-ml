import numpy as np

def dynamic_tanh(x: np.ndarray, alpha: float, gamma: float, beta: float) -> list[float]:
    # Your code here
    out = (np.exp(alpha*x) - np.exp(-alpha*x)) / (np.exp(alpha*x) + np.exp(-alpha*x))
    return gamma * out + beta
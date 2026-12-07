import numpy as np

def fake_quantize_symmetric(x: np.ndarray, scale: float, bits: int = 8) -> np.ndarray:
    """qmax=2^(bits-1)-1; return clamp(round(x/scale),-qmax,qmax)*scale"""
    # Your code here
    qmax = 2 ** (bits-1) - 1
    return np.clip(np.round(x / scale), -qmax, qmax) * scale

def fake_quantize_ste_grad(x: np.ndarray, scale: float, bits: int = 8) -> np.ndarray:
    """STE mask: 1 where |x/scale|<=qmax else 0."""
    # Your code here
    qmax = 2 ** (bits - 1) -1
    temp = np.zeros_like(x)
    return np.where(np.abs(x/scale) <= qmax, 1.0, temp)
    

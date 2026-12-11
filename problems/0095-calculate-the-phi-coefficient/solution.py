import numpy as np
def phi_corr(x: list[int], y: list[int]) -> float:
    """
    Calculate the Phi coefficient between two binary variables.

    Args:
    x (list[int]): A list of binary values (0 or 1).
    y (list[int]): A list of binary values (0 or 1).

    Returns:
    float: The Phi coefficient rounded to 4 decimal places.
    """
    # Your code here
    x = np.asarray(x)
    y = np.asarray(y)
    denom = (np.var(x) * np.var(y)) ** 0.5 
    if denom == 0:
        return 0.0
    val = np.mean((x - np.mean(x))*(y - np.mean(y))) / denom
    return round(val,4)
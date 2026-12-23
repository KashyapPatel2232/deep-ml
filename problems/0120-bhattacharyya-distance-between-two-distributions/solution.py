import numpy as np

def bhattacharyya_distance(p: list[float], q: list[float]) -> float:
    # Your code here
    if len(p) == 0 or len(q) == 0:
        return 0.0
    elif len(p) != len(q):
        return 0.0
    p = np.asarray(p)
    q = np.asarray(q)
    bc = np.sum(np.sqrt(p*q))
    bp = -np.log(bc)
    return bp
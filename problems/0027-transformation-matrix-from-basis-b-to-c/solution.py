import numpy as np
def transform_basis(B: list[list[int]], C: list[list[int]]) -> list[list[float]]:
    C_arr = np.array(C, dtype = float)
    B_arr = np.array(B, dtype = float)
    P = np.linalg.solve(C_arr, B_arr)
    return P.tolist()
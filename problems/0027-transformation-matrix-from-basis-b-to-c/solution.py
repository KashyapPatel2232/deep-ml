import torch
from typing import List

def transform_basis(B: List[List[float]], C: List[List[float]]) -> List[List[float]]:
    C_t = torch.tensor(C, dtype=torch.float64)
    B_t = torch.tensor(B, dtype=torch.float64)
    P = torch.linalg.solve(C_t, B_t)
    return torch.round(P, decimals=4).tolist()
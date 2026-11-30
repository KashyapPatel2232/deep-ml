import torch
import torch.nn.functional as F

def pattern_weaver(n: int, crystal_values: list, dimension: int) -> list:
    values = torch.as_tensor(crystal_values, dtype=torch.float64)
    scores = torch.outer(values, values) / (dimension ** 0.5)
    weights = F.softmax(scores, dim=-1)
    output = torch.matmul(weights, values)
    return torch.round(output, decimals=4)
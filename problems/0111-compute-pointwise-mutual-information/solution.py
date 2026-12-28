import torch


def compute_pmi(
    joint_counts: int,
    total_counts_x: int,
    total_counts_y: int,
    total_samples: int,
) -> torch.Tensor:
  if joint_counts == 0:
    return torch.tensor(float('-inf'))

  joint_counts = torch.tensor(joint_counts, dtype=torch.float32)
  total_counts_x = torch.tensor(total_counts_x, dtype=torch.float32)
  total_counts_y = torch.tensor(total_counts_y, dtype=torch.float32)
  total_samples = torch.tensor(total_samples, dtype=torch.float32)

  pmi = torch.log2(
      (total_samples * joint_counts) / (total_counts_x * total_counts_y)
  )
  return torch.round(pmi, decimals=3)
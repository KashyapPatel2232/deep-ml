import math
from tinygrad import Tensor


def compute_pmi(
    joint_counts: int,
    total_counts_x: int,
    total_counts_y: int,
    total_samples: int,
) -> Tensor:
  if joint_counts == 0:
    return Tensor(float('-inf'))

  joint_counts = Tensor(float(joint_counts))
  total_counts_x = Tensor(float(total_counts_x))
  total_counts_y = Tensor(float(total_counts_y))
  total_samples = Tensor(float(total_samples))

  pmi = (
      (total_samples * joint_counts) / (total_counts_x * total_counts_y)
  ).log() / math.log(2)
  return round(pmi.item(), 3)
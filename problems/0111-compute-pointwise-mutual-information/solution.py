import numpy as np

def compute_pmi(joint_counts, total_counts_x, total_counts_y, total_samples):
    # Implement PMI calculation here
    return np.log2(total_samples* joint_counts / (total_counts_x * total_counts_y))
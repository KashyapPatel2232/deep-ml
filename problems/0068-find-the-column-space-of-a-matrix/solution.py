import numpy as np

def matrix_image(A):
    # Write your code here
    pivots = []
    for j in range(A.shape[1]):
        if np.linalg.matrix_rank(A[:, pivots + [j]]) > len(pivots):
            pivots.append(j)
    return A[:, pivots]

import torch

def matrix_image(A: torch.Tensor) -> torch.Tensor:
    """
    Compute the column space (image) of a matrix A.
    Returns the basis vectors (original columns) that span the column space.

    Args:
        A: Input matrix as a torch.Tensor

    Returns:
        torch.Tensor: Matrix whose columns form a basis for the column space of A
    """
    # Write your code here
    A_float = A.to(torch.float64)
    pivots = []
    for j in range(A.shape[1]):
        if torch.linalg.matrix_rank(A_float[:, pivots + [j]]) > len(pivots):
            pivots.append(j)
    return A[:, pivots]

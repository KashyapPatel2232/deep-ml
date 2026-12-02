import torch

def translate_object(points, tx, ty) -> torch.Tensor:
    """
    Apply a 2D translation matrix to a set of points.
    
    Args:
        points: list of [x, y] coordinates or torch.Tensor of shape (N, 2)
        tx: translation distance in x direction
        ty: translation distance in y direction
    
    Returns:
        torch.Tensor of translated points with shape (N, 2)
    """
    translated_points = torch.tensor(points,dtype = float)
    translated_points = translated_points + torch.tensor([[tx, ty]], dtype=float)
    return translated_points
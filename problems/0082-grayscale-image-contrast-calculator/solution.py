import torch

def calculate_contrast(img: torch.Tensor) -> float:
    """
    Calculate the contrast of a grayscale image.
    Args:
        img (torch.Tensor): 2D tensor representing a grayscale image with pixel values between 0 and 255.
    Returns:
        float: Contrast value rounded to 3 decimal places.
    """
    # Your code here
    return (torch.max(img) - torch.min(img)).item()
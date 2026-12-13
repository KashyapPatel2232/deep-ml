import torch

def rgb_to_grayscale(image):
    """
    Convert an RGB image to grayscale using luminosity method.
    
    Args:
        image: RGB image as list or torch.Tensor of shape (H, W, 3)
               with values in range [0, 255]
    
    Returns:
        Grayscale image as 2D list with integer values,
        or -1 if input is invalid
    """
    # Write your code here
    image = torch.tensor(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] == 0 or image.shape[1] == 0:
        return -1
    if torch.any((image < 0) | (image > 255)):
        return -1
    gray = image[:,:, 0] * 0.299 + image[:,:, 1] * 0.587 + image[:,:, 2]* 0.114
    return torch.round(gray).int().tolist()
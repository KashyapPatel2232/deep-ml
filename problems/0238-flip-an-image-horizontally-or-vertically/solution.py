import torch

def flip_image(image, direction):
    """
    Flip an image horizontally or vertically.
    
    Args:
        image: 2D or 3D list/array/tensor representing a grayscale or RGB image
        direction: string, either 'horizontal' or 'vertical'
    
    Returns:
        Flipped image as a nested list, or -1 if input is invalid
    """
    # Your code here
    image = torch.tensor(image)
    if image.ndim not in (2, 3) or direction not in ['horizontal', 'vertical']:
        return -1
    if direction == "horizontal":
        return torch.flip(image, dims =[1]).tolist()
    else:
        return torch.flip(image, dims = [0]).tolist()
import numpy as np

def flip_image(image, direction):
    """
    Flip an image horizontally or vertically.
    
    Args:
        image: 2D or 3D list/array representing a grayscale or RGB image
        direction: string, either 'horizontal' or 'vertical'
    
    Returns:
        Flipped image as a nested list, or -1 if input is invalid
    """
    # Your code here
    image = np.asarray(image)
    if image.ndim not in (2, 3) or direction not in ['horizontal', 'vertical']:
        return -1
    if direction == "horizontal":
        return image[:, ::-1].tolist()
    else:
        return image[::-1, :].tolist()
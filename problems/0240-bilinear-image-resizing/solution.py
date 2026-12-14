import numpy as np

def bilinear_resize(image, new_height: int, new_width: int) -> list:
    """
    Resize an image using bilinear interpolation.
    
    Args:
        image: 2D (grayscale) or 3D (RGB) array representing an image
        new_height: Target height of the resized image
        new_width: Target width of the resized image
    
    Returns:
        Resized image as a nested list with values rounded to 2 decimal places
    """
    # Your code here
    image = np.asarray(image)
    ho, wo = image.shape[:2]

    out_shape = (new_height, new_width) + image.shape[2:]
    output = np.zeros(out_shape, dtype = float)

    for i in range(new_height):
        for j in range(new_width):
            new_y = i * ho / new_height
            new_x = j * wo / new_width

            yo = int(np.floor(new_y))
            xo = int(np.floor(new_x))
            y1 = min(yo + 1, ho - 1)
            x1 = min(xo + 1, wo - 1)
            dy = new_y - yo
            dx = new_x - xo
            output[i, j] = (1 - dx)*(1- dy)*image[yo, xo] + dx * (1-dy)* image[yo, x1] + (1-dx)*dy*image[y1, xo] + dx*dy*image[y1, x1]
    return np.round(output, 2).tolist()




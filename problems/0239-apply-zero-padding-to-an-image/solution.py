import torch

def zero_pad_image(img, pad_width):
    """
    Add zero padding around a grayscale image.
    
    Args:
        img: 2D list or torch.Tensor of pixel values
        pad_width: integer number of pixels to pad on each side
    
    Returns:
        Padded image as 2D list with integer values,
        or -1 if input is invalid
    """
    # Write your code here
    img = torch.tensor(img)
    if img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0 or pad_width < 0:
        return -1
    img_pad = torch.nn.functional.pad(img, (pad_width,pad_width, pad_width,pad_width), mode = 'constant', value = 0)
    return img_pad.tolist()
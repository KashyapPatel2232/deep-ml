import torch


def calculate_brightness(img) -> float:
    """
    Calculate the average brightness of a grayscale
    image using PyTorch.
    Args:
        img: A 2D list where each element
             represents a pixel value between 0-255.
    Returns:
        The average brightness rounded to two
        decimal places, or -1 for invalid inputs.
    """
    if not isinstance(img, list) or len(img) == 0:
        return -1

    row_len = len(img[0])
    if row_len == 0:
        return -1

    for row in img:
        if not isinstance(row, list) or len(row) != row_len:
            return -1
        for pixel in row:
            if isinstance(pixel, bool) or not isinstance(pixel, (int, float)):
                return -1
            if pixel < 0 or pixel > 255:
                return -1

    tensor = torch.tensor(img, dtype=torch.float32)
    return round(tensor.mean().item(), 2)
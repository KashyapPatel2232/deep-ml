from tinygrad.tensor import Tensor

def sobel_edge_detection(image):
    """
    Apply Sobel edge detection to a grayscale image.
    
    Args:
        image: 2D list/array representing a grayscale image
               with values in range [0, 255]
    
    Returns:
        Edge magnitude image as 2D list with integer values (0-255),
        or -1 if input is invalid
    """
    # Your code here
    try:
        img = image.float() if isinstance(image, Tensor) else Tensor(image).float()
    except Exception:
        return -1

    if len(img.shape) != 2:
        return -1

    H, W = img.shape
    if H < 3 or W < 3:
        return -1

    if (img != img).any().item() or img.min().item() < 0 or img.max().item() > 255:
        return -1

    img_4d = img.reshape(1, 1, H, W)

    sobel_x = Tensor([[-1.0, 0.0, 1.0],
                      [-2.0, 0.0, 2.0],
                      [-1.0, 0.0, 1.0]]).reshape(1, 1, 3, 3)
    sobel_y = Tensor([[-1.0, -2.0, -1.0],
                      [0.0, 0.0, 0.0],
                      [1.0, 2.0, 1.0]]).reshape(1, 1, 3, 3)

    gx = img_4d.conv2d(sobel_x)
    gy = img_4d.conv2d(sobel_y)

    mag = (gx * gx + gy * gy).sqrt().reshape(H - 2, W - 2)

    max_val = mag.max().item()
    if max_val > 0:
        mag = (mag / max_val) * 255.0

    return [[int(round(v)) for v in row] for row in mag.tolist()]
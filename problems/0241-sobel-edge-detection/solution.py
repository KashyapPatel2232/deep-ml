import torch
import torch.nn.functional as F

def sobel_edge_detection(image):
    try:
        img = torch.as_tensor(image, dtype=torch.float32)
    except (ValueError, TypeError, RuntimeError):
        return -1

    if img.ndim != 2 or img.numel() == 0:
        return -1

    H, W = img.shape
    if H < 3 or W < 3:
        return -1

    if torch.isnan(img).any() or ((img < 0) | (img > 255)).any():
        return -1

    img_4d = img.unsqueeze(0).unsqueeze(0)

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0],
                            [-2.0, 0.0, 2.0],
                            [-1.0, 0.0, 1.0]], device=img.device).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-1, -2)

    gx = F.conv2d(img_4d, sobel_x)
    gy = F.conv2d(img_4d, sobel_y)

    mag = torch.sqrt(gx**2 + gy**2).squeeze(0).squeeze(0)

    max_val = mag.max()
    if max_val > 0:
        mag = (mag / max_val) * 255.0

    return torch.round(mag).to(torch.int64).tolist()
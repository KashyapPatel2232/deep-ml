import numpy as np

def sobel_edge_detection(image):
    try:
        img = np.asarray(image, dtype=float)
    except (ValueError, TypeError):
        return -1

    if img.ndim != 2 or img.size == 0:
        return -1

    H, W = img.shape
    if H < 3 or W < 3:
        return -1

    if np.any(np.isnan(img)) or np.any((img < 0) | (img > 255)):
        return -1

    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=float)
    sobel_y = sobel_x.T

    out = np.zeros((H - 2, W - 2), dtype=float)

    for i in range(H - 2):
        for j in range(W - 2):
            patch = img[i:i+3, j:j+3]
            gx = np.sum(patch * sobel_x)
            gy = np.sum(patch * sobel_y)
            out[i, j] = np.sqrt(gx**2 + gy**2)

    max_val = np.max(out)
    if max_val > 0:
        out = (out / max_val) * 255.0

    return np.round(out).astype(int).tolist()
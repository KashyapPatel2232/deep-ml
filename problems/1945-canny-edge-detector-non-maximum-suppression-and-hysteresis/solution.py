import numpy as np

def sobel_gradients(img):
    img = np.asarray(img, dtype=float)
    p = np.pad(img, pad_width=1, mode="reflect")

    gx = (
        (p[:-2, 2:] - p[:-2, :-2])
        + 2.0 * (p[1:-1, 2:] - p[1:-1, :-2])
        + (p[2:, 2:] - p[2:, :-2])
    )
    gy = (
        (p[2:, :-2] - p[:-2, :-2])
        + 2.0 * (p[2:, 1:-1] - p[:-2, 1:-1])
        + (p[2:, 2:] - p[:-2, 2:])
    )
    return gx, gy

def nonmax_suppression(mag, gx, gy):
    mag = np.asarray(mag, dtype=float)
    gx = np.asarray(gx, dtype=float)
    gy = np.asarray(gy, dtype=float)
    out = np.zeros_like(mag, dtype=float)

    if mag.shape[0] < 3 or mag.shape[1] < 3:
        return out

    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    a = angle[1:-1, 1:-1]
    m = mag[1:-1, 1:-1]

    n1 = np.empty_like(m)
    n2 = np.empty_like(m)

    mask0 = (a < 22.5) | (a >= 157.5)
    n1[mask0] = mag[1:-1, :-2][mask0]
    n2[mask0] = mag[1:-1, 2:][mask0]

    mask45 = (a >= 22.5) & (a < 67.5)
    n1[mask45] = mag[:-2, :-2][mask45]
    n2[mask45] = mag[2:, 2:][mask45]

    mask90 = (a >= 67.5) & (a < 112.5)
    n1[mask90] = mag[:-2, 1:-1][mask90]
    n2[mask90] = mag[2:, 1:-1][mask90]

    mask135 = (a >= 112.5) & (a < 157.5)
    n1[mask135] = mag[:-2, 2:][mask135]
    n2[mask135] = mag[2:, :-2][mask135]

    keep = (m >= n1) & (m >= n2)
    out[1:-1, 1:-1] = np.where(keep, m, 0.0)
    return out

def hysteresis(nms, low, high):
    nms = np.asarray(nms, dtype=float)
    H, W = nms.shape
    strong = nms >= high
    candidate = nms >= low
    edges = np.zeros((H, W), dtype=int)

    stack = list(zip(*np.nonzero(strong)))
    for r, c in stack:
        edges[r, c] = 1

    while stack:
        r, c = stack.pop()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and candidate[nr, nc] and not edges[nr, nc]:
                    edges[nr, nc] = 1
                    stack.append((nr, nc))

    return edges

def canny(img, low, high):
    gx, gy = sobel_gradients(img)
    mag = np.hypot(gx, gy)
    nms = nonmax_suppression(mag, gx, gy)
    return hysteresis(nms, low, high)

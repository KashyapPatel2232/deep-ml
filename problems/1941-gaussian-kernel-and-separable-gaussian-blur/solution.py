import numpy as np

def gaussian_kernel_1d(sigma, radius=None):
    if radius is None:
        radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=float)
    num = np.exp(-x**2 / (2 * sigma**2))
    return num / np.sum(num)

def gaussian_kernel_2d(sigma, radius=None):
    if radius is None:
        radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=float)
    num = np.exp(-x**2 / (2 * sigma**2))
    out1 = num / np.sum(num)
    return np.outer(out1, out1)

def blur_2d(img, sigma, radius=None):
    img = np.asarray(img, dtype = float)
    G = gaussian_kernel_2d(sigma, radius)
    k = G.shape[0]
    r = k //2
    H, W = img.shape

    padded = np.pad(img, pad_width = r, mode = "reflect")
    out = np.zeros((H, W), dtype = float)

    for u in range(k):
        for v in range(k):
            out += G[u, v] * padded[u : u+H, v: v+W]
    
    return out

def blur_separable(img, sigma, radius=None):
    img = np.asarray(img, dtype = float)
    g = gaussian_kernel_1d(sigma, radius)
    k = len(g)
    r = k//2
    H, W = img.shape

    padded_v = np.pad(img, ((r, r), (0,0)), mode = "reflect")
    tmp = np.zeros((H, W), dtype = float)
    for u in range(k):
        tmp += g[u] * padded_v[u: u + H, :]

    padded_h = np.pad(tmp, ((0, 0), (r, r)), mode="reflect")
    out = np.zeros((H, W), dtype=float)
    for v in range(k):
        out += g[v] * padded_h[:, v : v + W]

    return out


def blur_cost(H, W, radius):
    k = 2 * radius + 1
    mults_2d = H * W * k * k
    mults_seperable = 2 * H * W * k
    return [int(mults_2d), int(mults_seperable)]

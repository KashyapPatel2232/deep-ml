import numpy as np

K = np.asarray([1,4,6,4,1], dtype = float) / 16.0

def _blur_seperable(img, k):
    p0 = np.pad(img, ((2,2), (0,0)), mode = "reflect")
    col_blur = (
        k[0]*p0[0:-4]
        + k[1]*p0[1:-3]
        + k[2]*p0[2:-2]
        + k[3]*p0[3:-1]
        + k[4]*p0[4:]
    )
    p1 = np.pad(col_blur, ((0,0), (2,2)), mode = "reflect")
    return (
        k[0]*p1[:, 0:-4]
        + k[1]*p1[:, 1:-3]
        + k[2]*p1[:, 2:-2]
        + k[3]*p1[:, 3:-1]
        + k[4]*p1[:, 4:]
    )

def downsample(img):
    img = np.asarray(img, dtype = float)
    blurred = _blur_seperable(img, K)
    out = blurred[::2, ::2]
    return out

def upsample(img, shape):
    img = np.asarray(img, dtype = float)
    out = np.zeros(shape, dtype = float)
    out[::2, ::2] = img
    return _blur_seperable(out, 2.0*K)

def gaussian_pyramid(img, levels):
    pyr = [np.asarray(img, dtype = float)]
    for _ in range(levels - 1):
        pyr.append(downsample(pyr[-1]))
    return pyr

def laplacian_pyramid(img, levels):
    g_pyr = gaussian_pyramid(img, levels)
    l_pyr = []
    for i in range(levels - 1):
        pred = upsample(g_pyr[i+1], g_pyr[i].shape)
        l_pyr.append(g_pyr[i] - pred)
    l_pyr.append(g_pyr[-1])
    return l_pyr

def reconstruct(lap):
    cur = np.asarray(lap[-1], dtype = float)
    for i in range(len(lap) - 2, -1, -1):
        cur = upsample(cur, lap[i].shape) + lap[i]
    return cur

import numpy as np

def equalize_lut(img):
    img = np.asarray(img, dtype = np.uint8)
    h = np.bincount(img.ravel(), minlength = 256)
    c = np.cumsum(h)

    N = img.size
    v_min = int(img.min())
    c_min = int(c[v_min])

    if N == c_min:
        return np.arange(256, dtype = np.uint8)
    
    denom = N - c_min
    lut = np.zeros(256, dtype = np.uint8)

    num = (c[v_min:]-c_min) * 255
    lut[v_min:] = (2*num + denom) // (2*denom)

    return lut

def equalize_hist(img):
    arr = np.asarray(img, dtype = np.uint8)
    lut = equalize_lut(arr)
    return lut[arr].astype(np.uint8)
    

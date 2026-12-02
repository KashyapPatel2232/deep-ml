import numpy as np
def calculate_brightness(img):
    # Write your code here
    if not isinstance(img, list) or len(img) == 0:
        return -1
    row_len = len(img[0])
    if row_len == 0:
        return -1

    for row in img:
        if not isinstance(row, list) or len(row) != row_len:
            return -1
        for pixel in row:
            if isinstance(pixel, bool) or not isinstance(pixel, (int, float, np.number)):
                return -1
            if pixel < 0 or pixel > 255:
                return -1
    arr = np.asarray(img, dtype = float)
    return round(float(np.mean(arr)), 2)

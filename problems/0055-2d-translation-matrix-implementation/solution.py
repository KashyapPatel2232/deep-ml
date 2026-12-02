import numpy as np

def translate_object(points, tx, ty):
    translated_points = np.asarray(points, dtype=float)
    translated_points = translated_points + np.asarray([[tx, ty]], dtype=float)
    return translated_points.tolist()
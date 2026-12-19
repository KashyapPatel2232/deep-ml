
import numpy as np

def jaccard_index(y_true, y_pred):
    # Write your code here
    if sum(y_pred) == 0 or sum(y_true) == 0:
        return 0.0
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    result = np.sum(y_pred * y_true) / (np.sum(y_pred + y_true) - np.sum(y_pred * y_true))
    return round(result, 3)

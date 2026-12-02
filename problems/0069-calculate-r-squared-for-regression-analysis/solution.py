
import numpy as np

def r_squared(y_true, y_pred):
    # Write your code here
    y_mean = np.mean(y_true)
    SSR = np.sum((y_pred - y_true)**2)
    SST = np.sum((y_true - y_mean)**2)
    return 1 - SSR / SST

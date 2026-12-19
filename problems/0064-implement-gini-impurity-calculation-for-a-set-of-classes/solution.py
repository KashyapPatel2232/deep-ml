
import numpy as np

def gini_impurity(y):
    """
    Calculate Gini Impurity for a list of class labels.

    :param y: List of class labels
    :return: Gini Impurity rounded to three decimal places
    """
    y = np.asarray(y)
    uniq = np.unique(y)
    freq = np.zeros_like(uniq)
    for i in range(len(y)):
        idx = np.where(uniq == y[i])[0]
        freq[idx] += 1
    val = 1-np.sum((freq / len(y))**2)
    return round(val,3)
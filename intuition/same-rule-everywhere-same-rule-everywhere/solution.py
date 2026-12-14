import numpy as np
def blur(row):
    # row: pixel brightnesses, left to right
    # return one value per pixel that has both neighbours
    # (len(row) - 2 of them)
    output = []
    row = np.asarray(row)
    for i in range(len(row)-2):
        temp = np.mean(row[i:i+3])
        output.append(temp)
    return output

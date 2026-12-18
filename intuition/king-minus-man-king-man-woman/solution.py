import numpy as np

def complete(a, b, c, vectors):
    # "a is to b as c is to ?", e.g. complete("man", "king", "woman", vectors)
    # a, b, c: words: a is to b as c is to ?
    # vectors: {"man": [1.0, 1.0], "king": [4.0, 1.0], ...}
    # return a word: the closest word to c
    target = np.array(vectors[b]) - np.array(vectors[a]) + np.array(vectors[c])
    target_norm = np.linalg.norm(target)

    nearest = None
    best_sim = -np.inf

    for k, v in vectors.items():
        if k in (a, b, c):
            continue
        vec = np.array(v)
        v_norm = np.linalg.norm(vec)
        if v_norm == 0 or target_norm == 0:
            continue
        sim = np.dot(vec, target) / (v_norm * target_norm)
        if sim > best_sim:
            best_sim = sim
            nearest = k

    return nearest
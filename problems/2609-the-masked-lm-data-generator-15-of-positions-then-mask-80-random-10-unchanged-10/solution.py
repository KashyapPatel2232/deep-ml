import numpy as np


def mask_tokens(ids, special_ids, mask_id, vocab_low, vocab_high, rng):
    """Choose 15% of the ordinary positions and corrupt them 80/10/10; return (inputs, labels)."""
    total = 0
    inputs = list(ids)
    labels = [-1]*len(ids)
    for i in range(len(ids)):
        if ids[i] not in special_ids:
            total += 1
    candidates = [i for i, tok in enumerate(ids) if tok not in special_ids]
    n = len(candidates)
    if n==0:
        return inputs, labels
    k = max(1, (3*n + 10)//20)
    idx = rng.choice(n, size =k, replace=False)
    chosen_position = sorted(candidates[j] for j in idx)
    for pos in chosen_position:
        labels[pos] = ids[pos]
        u = rng.random()
        if u < 0.8:
            inputs[pos] = mask_id
        elif u < 0.9:
            inputs[pos] = int(rng.integers(vocab_low, vocab_high))

    return inputs, labels

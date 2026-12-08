import numpy as np

def stochastic_round_bf16(grads, rand_ints):
    """
    Stochastically round FP32 gradients to BF16 precision.
    grads: list of floats
    rand_ints: list of ints in [0, 65536)
    Returns: list of floats (BF16-rounded values stored as FP32)
    """
    g = np.asarray(grads, dtype = np.float32)
    r = np.asarray(rand_ints, dtype = np.uint32)

    bits = g.view(np.uint32)

    rounded_bits = (bits + r) & np.uint32(0xFFFF0000)

    return rounded_bits.view(np.float32).tolist()


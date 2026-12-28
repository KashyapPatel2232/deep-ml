import math
def pass_at_k(tries, correct, k):
    # tries: how many answers the model wrote
    # correct: how many of them are right
    # k: how many different answers you pick at random
    # return the chance at least one of your k is right
    if k > tries - correct:
        return 1.0
    elif k == 0:
        return 0.0
    return 1 - math.comb(tries - correct,k) / math.comb(tries, k)

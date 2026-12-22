import math

def binomial_probability(n: int, k: int, p: float) -> float:
    """
    Calculate the probability of exactly k successes in n Bernoulli trials.
    
    Args:
        n: Total number of trials
        k: Number of successes
        p: Probability of success on each trial
    
    Returns:
        Probability of k successes
    """
    # Your code here
    binomial_coeff = math.comb(n, k)
    prob = binomial_coeff * (p**k) * ((1 - p)**(n-k))
    return round(prob, 5)
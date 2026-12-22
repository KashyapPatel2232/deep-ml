import torch


def binomial_probability(n: int, k: int, p: float) -> torch.Tensor:
    """
    Calculate the probability of exactly k successes in n Bernoulli trials.
    
    Args:
        n: Total number of trials
        k: Number of successes
        p: Probability of success on each trial
    
    Returns:
        Probability of k successes as a torch.Tensor scalar
    """
    dist = torch.distributions.Binomial(total_count=n, probs=p)
    prob = torch.exp(dist.log_prob(torch.tensor(float(k))))
    return torch.round(prob * 1e5) / 1e5
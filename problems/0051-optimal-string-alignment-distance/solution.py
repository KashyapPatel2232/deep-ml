import torch

def OSA(source: str, target: str) -> torch.Tensor:
    m, n = len(source), len(target)
    dp = torch.zeros((m + 1, n + 1), dtype=torch.long)

    dp[:, 0] = torch.arange(m + 1, dtype=torch.long)
    dp[0, :] = torch.arange(n + 1, dtype=torch.long)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if source[i - 1] == target[j - 1] else 1

            dp[i, j] = min(
                dp[i - 1, j] + 1,        # Deletion
                dp[i, j - 1] + 1,        # Insertion
                dp[i - 1, j - 1] + cost  # Substitution
            )

            # Transposition of two adjacent characters
            if (
                i > 1
                and j > 1
                and source[i - 1] == target[j - 2]
                and source[i - 2] == target[j - 1]
            ):
                dp[i, j] = min(dp[i, j], dp[i - 2, j - 2] + 1)

    return dp[m, n]
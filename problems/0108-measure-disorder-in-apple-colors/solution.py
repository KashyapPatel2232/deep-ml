from collections import Counter

def disorder(apples: list) -> float:
    """
    Compute the disorder in a basket of apples using Gini impurity.
    """
    if not apples:
        return 0.0
    
    n = len(apples)
    counts = Counter(apples)
    gini = 1.0 - sum((count / n) ** 2 for count in counts.values())
    return gini
import numpy as np
def unigram_probability(corpus: str, word: str) -> float:
    # Your code here
    tokens = corpus.split()
    count = tokens.count(word)
    return round(count / len(tokens), 4)
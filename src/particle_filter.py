import numpy as np

def update_weights(weights, log_score):
    log_weight = np.log(weights) + log_score
    log_weight = log_weight - log_weight.max()
    new_weight = np.exp(log_weight)   
    new_weight = new_weight / new_weight.sum()
    return new_weight

def effective_sample_size(weights):
    ESS = 1 / sum(weights ** 2).sum()
    return ESS

def systematic_resample(weights, rng):
    n = len(weights)
    # N evenly spaced pointers, shifted by one random spin
    pointers = (rng.random() + np.arange(n)) / n
    # where each slice of the wheel ends (running total of weights)
    edges = np.cumsum(weights)
    # which slice each pointer falls into
    idx = np.searchsorted(edges, pointers)
    # safety: never go past the last particle
    idx = np.minimum(idx, n - 1)
    return idx

if __name__ == "__main__":
   ...
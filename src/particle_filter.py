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
    w = np.array([1/3, 1/3, 1/3])
    s = np.array([-1.0, -3.0, -2.0])
    rng = np.random.default_rng(42)
    print(systematic_resample(np.array([0.5, 0.3, 0.2, 0.0]), rng))
    print(update_weights(w, s))
    print(effective_sample_size(np.array([0.25, 0.25, 0.25, 0.25])))
    print(effective_sample_size(np.array([1.0, 0.0, 0.0, 0.0])))
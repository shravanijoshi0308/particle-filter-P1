import numpy as np
from itertools import permutations


def log_likelihood(particles, reading, sigma):
    
    n_balls = particles.shape[1]

    # guessed positions and camera dots, with extra axes so every ball meets every dot
    guess = particles[:, :, None, :2]
    dots = reading[None, None, :, :]

    # squared distance from each guessed ball to each dot
    sq_dist = ((guess - dots) ** 2).sum(axis=-1)

    # bell curve score of each ball-dot pair, kept as a log
    pair_log = -sq_dist / (2 * sigma ** 2)

    # the camera order is random, so try every way of pairing balls with dots
    balls = np.arange(n_balls)
    perm_log = []
    for perm in permutations(range(n_balls)):
        # ball i goes with dot perm[i], add up the scores of all pairs
        perm_log.append(pair_log[:, balls, list(perm)].sum(axis=1))
    perm_log = np.stack(perm_log, axis=1)

    # average over all pairings; subtract the biggest first so exp() does not round to 0
    biggest = perm_log.max(axis=1, keepdims=True)
    log_w = biggest[:, 0] + np.log(np.exp(perm_log - biggest).mean(axis=1))
    return log_w
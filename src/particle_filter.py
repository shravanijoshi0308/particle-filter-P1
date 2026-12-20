"""particle_filter.py
This file is the brain of the particle filter.
At every filter step it moves all particles (predict), scores them
against the camera reading if there is one (update), and replaces
bad guesses with copies of good ones when needed (resample).

    weights: how much we trust each particle, they add up to 1
    log_score: score of each particle from the observation model
    ess: effective sample size, how many particles really count
    idx: which particles get copied when resampling

 @Author: Shravani Joshi
"""

import numpy as np

from src.initialization import init_particles
from src.motion_model import move_particles
from src.observation_model import log_likelihood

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
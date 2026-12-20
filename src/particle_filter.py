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

def run_filter(observations, cfg, rng):
    
    # start: random guesses spread over the whole box, all equally trusted
    particles = init_particles(cfg.N_PARTICLES, cfg.NUM_BALLS, cfg.WIDTH,
                               cfg.HEIGHT, cfg.V_MAX_INIT, rng)
    weights = np.ones(cfg.N_PARTICLES) / cfg.N_PARTICLES

    frames, all_particles, all_weights, had_obs = [], [], [], []

    # the filter makes one step every FILTER_EVERY simulation frames
    for i in range(0, len(observations), cfg.FILTER_EVERY):

        # 1. predict: move the particles, in the same small steps as the real balls
        if i > 0:
            for _ in range(cfg.FILTER_EVERY):
                particles = move_particles(particles, cfg.DT, cfg.GRAVITY,
                                           cfg.WIDTH, cfg.HEIGHT,
                                           cfg.BOUNCING_FACTOR,
                                           cfg.VELOCITY_THRESHOLD,
                                           cfg.PROCESS_NOISE_POS,
                                           cfg.PROCESS_NOISE_VEL, rng)

        # 2. update: only if the camera gave a reading at this frame
        z = observations[i]
        if z is not None:
            log_score = log_likelihood(particles, z, cfg.SIGMA)
            weights = update_weights(weights, log_score)

            # 3. resample: only if too few particles really count
            if effective_sample_size(weights) < cfg.RESAMPLE_THRESHOLD * cfg.N_PARTICLES:
                idx = systematic_resample(weights, rng)
                particles = particles[idx]
                weights = np.ones(cfg.N_PARTICLES) / cfg.N_PARTICLES

        # save this step for the estimation and the pictures
        frames.append(i)
        all_particles.append(particles.astype(np.float32))
        all_weights.append(weights.copy())
        had_obs.append(z is not None)

    return {
        "frames": np.array(frames),
        "particles": np.array(all_particles),
        "weights": np.array(all_weights),
        "had_obs": np.array(had_obs),
    }

if __name__ == "__main__":
   ...
"""particle_filter.py

This file is the brain of the particle filter.
At every filter step it moves all particles (predict), scores them against the camera reading if there is one (update), and replaces
bad guesses with copies of good ones when needed (resample).

    weights: how much we trust each particle, they add up to 1
    log_score: score of each particle from the observation model
    ess: effective sample size, how many particles really count
    idx: which particles get copied when resampling
    observations: list with one entry per simulation frame,a camera reading (n, 2) or None
    config: the config module with all settings
    rng: random number generator
    frames:    simulation frame number of the step
    particles: all particles, shape (steps, N, n, 4)
    all_weights: weights saved at every step, shape (steps, N)
    had_obs:   True if a camera reading was used at this step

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
    ess = 1 / (weights ** 2).sum()
    return ess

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

def spread_copies(particles, config, rng):
    particles = particles.copy()
    # balls lying still on the floor are not spread, so they stay at rest
    resting = (particles[:, :, 1] == 0) & (particles[:, :, 2] == 0) & (particles[:, :, 3] == 0)
    moving = ~resting
    position_spread = rng.normal(0, config.SPREAD_POS, size=particles[:, :, :2].shape)
    velocity_spread = rng.normal(0, config.SPREAD_VEL, size=particles[:, :, 2:].shape)
    particles[moving, :2] += position_spread[moving]
    particles[moving, 2:] += velocity_spread[moving]
    particles[:, :, 0] = np.clip(particles[:, :, 0], 0, config.WIDTH)
    particles[:, :, 1] = np.clip(particles[:, :, 1], 0, config.HEIGHT)
    return particles


def run_filter(observations, config, rng):

    # start: random guesses spread over the whole box, all equally trusted
    particles = init_particles(config.N_PARTICLES, config.NUM_BALLS, config.WIDTH,
                               config.HEIGHT, config.V_MAX_INIT, rng)
    weights = np.ones(config.N_PARTICLES) / config.N_PARTICLES

    frames, all_particles, all_weights, had_obs = [], [], [], []

    # go through the simulation frame by frame
    for i in range(len(observations)):

        # 1. predict: move the particles one small time step, like the real balls
        if i > 0:
            particles = move_particles(particles, config.DT, config.GRAVITY,
                                       config.WIDTH, config.HEIGHT,
                                       config.BOUNCING_FACTOR,
                                       config.VELOCITY_THRESHOLD,
                                       config.PROCESS_NOISE_POS,
                                       config.PROCESS_NOISE_VEL, rng)

        # 2. update: at every frame where the camera gave a reading
        #    (so no reading is missed, whatever OBS_INTERVAL is)
        z = observations[i]
        if z is not None:
            log_score = log_likelihood(particles, z, config.SIGMA)
            weights = update_weights(weights, log_score)

            # 3. resample: only if too few particles really count
            if effective_sample_size(weights) < config.RESAMPLE_THRESHOLD * config.N_PARTICLES:
                idx = systematic_resample(weights, rng)
                particles = particles[idx]
                weights = np.ones(config.N_PARTICLES) / config.N_PARTICLES

                # spread the copies a little, so they are not all identical
                particles = spread_copies(particles, config, rng)

        # save a filter step every FILTER_EVERY frames and at every reading
        if i % config.FILTER_EVERY == 0 or z is not None:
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
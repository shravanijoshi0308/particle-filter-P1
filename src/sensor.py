"""sensory.py
This file is bad camera file that watchs the balls. 
        positions_of_x_y: positions of x and y of the balls. 
        random_noise: random noise with standard deviation sigma
        noisy: positions with noise added
        sigma: noise size (standard deviation) in m
        rng: random number generator
        obs_interval: time between two readings in s
        blackout_start: when the camera fails in s
        blackout_duration: how long the camera stays off in s
@Author: Shravani Joshi
"""

import numpy as np


def observe(true_states, sigma, rng):
    # 1. take only the positions (x, y) of all balls
    positions_of_x_y = true_states[:, :2]
    # 2. add random noise with standard deviation sigma
    random_noise = rng.normal(0, sigma, size=positions_of_x_y.shape)
    noisy = positions_of_x_y + random_noise
    # 3. shuffle the order of the balls and return the noisy positions
    return rng.permutation(noisy)

def make_observations(film, dt, obs_interval, blackout_start, blackout_duration, sigma, rng):
    steps_between = round(obs_interval / dt)    # e.g. 0.5 / 0.01 = 50 frames
    observations = []

    for i in range(len(film)):
        t = i * dt                               # time of this frame in seconds
        # 1. is it picture time?  (hint: i % steps_between == 0)
        # 2. is the camera in blackout? (hint: t between start and start + duration)
        # 3. if picture time AND not blackout -> append observe(film[i], sigma, rng)
        #    else -> append None
        picture_time = i % steps_between == 0 
        camera_in_blackout = blackout_start <= t < blackout_start + blackout_duration
        if picture_time and not camera_in_blackout:
            observations.append(observe(film[i], sigma, rng))
        else:
            observations.append(None)
    return observations


if __name__ == "__main__":
    ... 

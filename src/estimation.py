"""
This file finds the n ball estimates in the particle cloud and give one final answer per ball.
    particles: all guesses, shape (N, n, 4)
    weights: weight of every particle, shape (N,)
 @Author: Shravani Joshi
"""

import numpy as np


def make_pile(particles, weights):
    n_balls = particles.shape[1]
    # flatten particles and balls into one long list of [x, y, vx, vy]
    points = particles.reshape(-1, 4).astype(np.float64)
    # each ball guess gets the weight of the particle it came from
    point_w = np.repeat(weights, n_balls)
    return points, point_w
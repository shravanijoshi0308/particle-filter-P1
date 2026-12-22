"""initialization.py

This makes the initial guess of the particle filter.
    n_particles: number of particles
    n_balls: number of balls n
    W, H: box width and height in m
    v_max: largest starting speed in each direction in m/s
    rng: random number generator
    random_x, random_y: random positions inside the box
    random_vx, random_vy: random velocities in any direction
    particles: all guesses, shape (n_particles, n_balls, 4)

@Author: Shravani Joshi
"""
import numpy as np

def init_particles(n_particles, n_balls, W, H, v_max, rng):
    random_x = rng.uniform(0, W, size=(n_particles, n_balls))
    random_y = rng.uniform(0, H, size=(n_particles, n_balls))
    random_vx = rng.uniform(-v_max, v_max, size=(n_particles, n_balls))
    random_vy = rng.uniform(-v_max, v_max, size=(n_particles, n_balls))
    particles = np.stack([random_x, random_y, random_vx, random_vy], axis=-1)
    return particles

if __name__ == "__main__":
    ...
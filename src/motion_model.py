"""motion_model.py

This file moves every particle one small time step. It uses the same physics as the real balls: gravity, bounces off the 4 walls with
bouncing factor e, and resting on the floor when the bounce is slower than v_min. Then a small random nudge is added, so the particles do
not all become copies of each other. Resting balls get no nudge.

    particles:    all guesses, shape (N, n, 4) = [x, y, vx, vy]
    dt:           time step in s
    g:            gravity in m/s^2
    W, H:         width and height of the box in m
    e:            bouncing factor (speed kept after a bounce)
    v_min:        below this bounce speed the ball stops
    pos_noise:    size of the random nudge on position
    vel_noise:    size of the random nudge on velocity
    rng:          random number generator
    resting:      balls already lying still on the floor
    hit_left, hit_right, hit_floor, hit_ceiling:  balls that hit a wall
    stop:         balls that bounce too slowly and come to rest
    moving:       balls that get the random nudge
    returns:      the moved particles, same shape as particles

@Author: Shravani Joshi
"""
import numpy as np 

def move_particles(particles, dt, g, W,H, e, v_min,pos_noise, vel_noise, rng):
    x = particles[:,:,0].copy()
    y = particles[:,:,1].copy()
    vx = particles[:,:,2].copy()
    vy = particles[:,:,3].copy()

    resting = (y==0) & (vx == 0) & (vy==0)

    new_vy = vy - g * dt
    new_x = x + vx * dt
    new_y = y + new_vy * dt

    # left wall: put back on the wall, flip and shrink vx
    hit_left = new_x < 0
    new_x[hit_left] = 0
    vx[hit_left] = -vx[hit_left] * e

    # right wall: put back on the wall, flip and shrink vx
    hit_right = new_x > W
    new_x[hit_right] = W
    vx[hit_right] = -vx[hit_right] * e

    # floor: put back on the floor, flip and shrink vy
    hit_floor = new_y < 0
    new_y[hit_floor] = 0
    new_vy[hit_floor] = -new_vy[hit_floor] * e

    # ceiling: put back on the ceiling, flip and shrink vy
    hit_ceiling = new_y > H
    new_y[hit_ceiling] = H
    new_vy[hit_ceiling] = -new_vy[hit_ceiling] * e

    # bounce on the floor too weak: the ball comes to rest
    stop = hit_floor & (new_vy < v_min)
    new_vy[stop] = 0
    vx[stop] = 0

    # balls that were already resting stay where they were
    new_x[resting] = x[resting]
    new_y[resting] = y[resting]
    new_vy[resting] = vy[resting]

    # put the 4 values back together
    new_particles = np.stack([new_x, new_y, vx, new_vy], axis=-1)

    # small random nudge, but not for balls lying still on the floor
    # (a resting ball should stay where it is)
    still_resting = (new_y == 0) & (vx == 0) & (new_vy == 0)
    moving = ~still_resting
    pos_nudge = rng.normal(0, pos_noise, size=new_particles[:, :, :2].shape)
    vel_nudge = rng.normal(0, vel_noise, size=new_particles[:, :, 2:].shape)
    new_particles[moving, :2] += pos_nudge[moving]
    new_particles[moving, 2:] += vel_nudge[moving]

    # keep every guess inside the box
    new_particles[:, :, 0] = np.clip(new_particles[:, :, 0], 0, W)
    new_particles[:, :, 1] = np.clip(new_particles[:, :, 1], 0, H)

    return new_particles

if __name__ == "__main__":
    ...
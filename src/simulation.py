"""
Simulation.py
This is the real world simulation of the particle filter.
 x: start position, left to right (m)
 y: start position, bottom to top (m)
 vx: velocity of ball in x direction
 vy: velocity of ball in y direction
 angle_deg: throwing angle of ball in degrees, converted to radians
 new_x: new position of ball in x direction after time step
 new_y: new position of ball in y direction after time step
 new_vy: new velocity of ball in y direction after time step
 dt: small time step in seconds
 g: gravity in m/s^2
 W: from config.py, width of the simulation in meters
 H: from config.py, height of the simulation in meters
 e: from config.py, bouncing factor of the ball

 @Author: Shravani Joshi"""

import numpy as np


def make_ball(x, y, speed, angle_deg):
    angle_rad = np.radians(angle_deg)
    # vx is the sideways part of the launch speed
    vx = speed * np.cos(angle_rad)
    # vy is the upward part of the launch speed
    vy = speed * np.sin(angle_rad)
    # returns the values of x, y, vx and vy in an array
    return np.array([x, y, vx, vy])


def step_ball(state, dt, g, W, H, e, v_min):
    """ this function moves the ball in simulation by one small time step"""
    x, y, vx, vy = state
    if y == 0 and vx == 0 and vy == 0:
        return state
    new_vy = vy - g * dt
    new_x = x + vx * dt
    new_y = y + new_vy * dt
    if new_x < 0:
        new_x = 0
        vx = -vx * e
    elif new_x > W:
        new_x = W
        vx = -vx * e
    if new_y < 0:
        new_y = 0
        new_vy = -new_vy * e
        if new_vy < v_min:
            new_vy = 0
            vx = 0
    elif new_y > H:
        new_y = H
        new_vy = -new_vy * e
    return np.array([new_x, new_y, vx, new_vy])


def simulate(balls, dt, total_time, g, W, H, e, v_min):
    """ this function runs all balls over time and saves their states"""
    n_steps = int(total_time / dt)
    history = [balls.copy()]          # frame 0 = the start
    for step in range(n_steps):
        step_balls = np.array([step_ball(ball, dt, g, W, H, e, v_min) for ball in balls])
        balls = step_balls
        history.append(step_balls)
    return np.array(history)


if __name__ == "__main__":
    ball = make_ball(10, 0, 20, 45)
    print(step_ball(ball, 0.01, 9.81, 50, 50, 0.8, 0.5))
    falling = np.array([10, 0.05, 0, -10])
    print(step_ball(falling, 0.01, 9.81, 50, 50, 0.8, 0.5))
    slow = np.array([10, 0.001, 3, -0.3])
    print(step_ball(slow, 0.01, 9.81, 50, 50, 0.8, 0.5))
    resting = np.array([10, 0, 0, 0])
    print(step_ball(resting, 0.01, 9.81, 50, 50, 0.8, 0.5))
    balls = np.array([make_ball(10, 0, 20, 45), make_ball(40, 5, 15, 120)])
    film = simulate(balls, 0.01, 40, 9.81, 50, 50, 0.8, 0.5)
    print(film.shape)
    print(film[-1])

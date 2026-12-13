"""
Simulation.py 
This is the real world simulation of the particle filter. 
 x:  start position, left to right(m)
 y: start position, bottom to top(m)
 vx: velocity of ball in x direction
 vy: velocity of ball in y direction
 angle_deg: throwing angle of ball in the degrees that are converted to radians
 new_x: new position of ball in x direction after time step 
 new_y: new position of ball in y direction after time step
 new_vy: new velocity of ball in y direction after time step
 dt: small time step in seconds
 g: gravity in m/s^2
 W: from config.py, width of the simulation in meters
 H: from config.py, height of the simulation in meters  
 e: from config.py, bouncing factor of the ball. 


 @Author: Shravani Joshi"""

import numpy as np

def make_ball(x, y, speed, angle_deg):
   angle_rad = np.radians(angle_deg)
   # vx calculates the velocity of x with respect to speed and time in cos angle
   vx = speed * np.cos(angle_rad)
   # vy calculates the velocity of y with respect to speed and time in sin angle
   vy = speed * np.sin(angle_rad)
   # returns the values of x,y, vx and vy in an array
   return np.array([x, y, vx, vy])

def step_ball(state,dt,g, W, H, e):
    """ this function  moves the ball in simulation by one small time step"""
    x, y, vx, vy = state
    new_x = x + vx * dt
    new_y = y + vy * dt
    new_vy = vy - g* dt
    if new_x < 0:
        new_x = 0
        vx = -vx * e
    elif new_x > W:
        new_x = W
        vx = -vx * e
    if new_y < 0:
        new_y = 0
        new_vy = -new_vy * e
    elif new_y > H:
        new_y = H
        new_vy = -new_vy * e   
    return np.array([new_x, new_y, vx, new_vy])                 

if __name__ == "__main__":
    ball = make_ball(10, 0, 20, 45)
    print(step_ball(ball, 0.01, 9.81, 50, 50, 0.8))
    falling = np.array([10, 0.05, 0, -10])
    print(step_ball(falling, 0.01, 9.81, 50, 50, 0.8))
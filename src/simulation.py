"""
Simulation.py 
This is the real world simulation of the particle filter. 
 x:  start position, left to right(m)
 y: start position, bottom to top(m)
 vx: velocity of ball in x direction
 vy: velocity of ball in y direction
 angle_deg: throwing angle of ball in the degrees that are converted to radians
 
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


if __name__ == "__main__":
    print(make_ball(10, 0, 20, 45))
"""
config.py 
Configurations for the particle filter simulation.
To run different experiments, change the values here and re-run.

@Author: Shravani Joshi
"""

#width and height in meters
WIDTH = 50.0
HEIGHT = 50.0

#gravity in m/s^2
GRAVITY = 9.81

# bouncing factor
BOUNCING_FACTOR = 0.8  

#velocity threshold in m/s
VELOCITY_THRESHOLD = 0.5

#small timestep in seconds
DT = 0.01

#total simulation time in seconds
TOTAL_TIME = 20.0

#number of balls
NUM_BALLS = 2

#seed
SEED = 42

#True: all balls start almost the same (similar launches), False: random launches
SIMILAR_LAUNCH = False

# sensor settings
#camera noise size (m)
SIGMA = 3.0
# time between two readings (s)
OBS_INTERVAL = 0.5
#when the camera fails (s)
BLACKOUT_START = 8.0
#how long it stays off (s)
BLACKOUT_DURATION  = 2.0

# particle filter settings

#no.of particles 
N_PARTICLES  = 2000

#speed limit for starting guess
V_MAX_INIT   =  25.0

# small random nudge added to every particle's position each step (m)
PROCESS_NOISE_POS = 0.05

# small random nudge added to every particle's velocity each step (m/s)
PROCESS_NOISE_VEL = 0.2

# the filter saves one step every this many simulation frames (1 = every frame, 0.01 s)
FILTER_EVERY = 1

# resample when fewer than this share of particles really count (0.5 = half)
RESAMPLE_THRESHOLD = 0.5

# small random spread of the copied particles after resampling (m and m/s)
SPREAD_POS = 0.5
SPREAD_VEL = 1.0
"""main.py
    
    Runs the whole particle filter: simulate the real balls, make the camera
    readings, run the filter, find the n ball estimates, shows the animation and resulting graphs.

    All settings are in config.py.

    Run with:  python main.py

 @Author: Shravani Joshi
"""

import numpy as np

import config as cfg
from src.simulation import make_ball, simulate
from src.sensor import make_observations
from src.particle_filter import run_filter
from src.estimation import estimate_balls
from src.visualize import show_animation
from src.plots import make_plots


def main():
    rng = np.random.default_rng(cfg.SEED)

    # 1. the real balls: random launch position, speed and angle inside the box
    balls = []
    for _ in range(cfg.NUM_BALLS):
        x = rng.uniform(0, cfg.WIDTH)
        y = rng.uniform(0, cfg.HEIGHT / 2)
        speed = rng.uniform(10, 20)
        angle = rng.uniform(0, 180)
        balls.append(make_ball(x, y, speed, angle))
    balls = np.array(balls)

    # 2. simulate the real balls over time
    film = simulate(balls, cfg.DT, cfg.TOTAL_TIME, cfg.GRAVITY, cfg.WIDTH, cfg.HEIGHT,
                    cfg.BOUNCING_FACTOR, cfg.VELOCITY_THRESHOLD)

    # 3. the bad camera: noisy, shuffled readings with a blackout
    observations = make_observations(film, cfg.DT, cfg.OBS_INTERVAL, cfg.BLACKOUT_START,
                                     cfg.BLACKOUT_DURATION, cfg.SIGMA, rng)

    # 4. run the particle filter
    result = run_filter(observations, cfg, rng)

    # 5. find the n balls at every filter step
    estimates = []
    previous_estimates = None
    for step in range(len(result["frames"])):
        previous_estimates = estimate_balls(result["particles"][step], result["weights"][step],
                                            previous_estimates)
        estimates.append(previous_estimates)
    estimates = np.array(estimates)
  
    # 6. result graphs (saved in the folder outputs, shown together with the animation)
    make_plots(film, observations, result, estimates, cfg)

    # 7. show the animation
    show_animation(film, observations, result, estimates, cfg)

if __name__ == "__main__":
    main()

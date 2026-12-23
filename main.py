"""main.py
    
    Runs the whole particle filter: simulate the real balls, make the camera
    readings, run the filter, find the n ball estimates, shows the animation and resulting graphs.

    All settings are in config.py.

    Run with:  python main.py

 @Author: Shravani Joshi
"""

import numpy as np

import config
from src.simulation import make_ball, simulate
from src.sensor import make_observations
from src.particle_filter import run_filter
from src.estimation import estimate_balls
from src.visualize import show_animation
from src.plots import make_plots


def main():
    rng = np.random.default_rng(config.SEED)

    #    SIMILAR_LAUNCH = False: every ball gets a random launch inside the box
    #    SIMILAR_LAUNCH = True:  ball 1 is random, the others copy it with small
    balls = []
    for i in range(config.NUM_BALLS):
        if config.SIMILAR_LAUNCH and i > 0:
            x = np.clip(first[0] + rng.uniform(-1, 1), 0, config.WIDTH)
            y = np.clip(first[1] + rng.uniform(-1, 1), 0, config.HEIGHT)
            speed = first[2] + rng.uniform(-1, 1)
            angle = first[3] + rng.uniform(-5, 5)
        else:
            x = rng.uniform(0, config.WIDTH)
            y = rng.uniform(0, config.HEIGHT / 2)
            speed = rng.uniform(10, 20)
            angle = rng.uniform(0, 180)
        if i == 0:
            first = (x, y, speed, angle)
        balls.append(make_ball(x, y, speed, angle))

    # 2. simulate the real balls over time
    film = simulate(balls, config.DT, config.TOTAL_TIME, config.GRAVITY, config.WIDTH, config.HEIGHT,
                    config.BOUNCING_FACTOR, config.VELOCITY_THRESHOLD)

    # 3. the bad camera: noisy, shuffled readings with a blackout
    observations = make_observations(film, config.DT, config.OBS_INTERVAL, config.BLACKOUT_START,
                                     config.BLACKOUT_DURATION, config.SIGMA, rng)

    # 4. run the particle filter
    result = run_filter(observations, config, rng)

    # 5. find the n balls at every filter step
    estimates = []
    previous_estimates = None
    for step in range(len(result["frames"])):
        previous_estimates = estimate_balls(result["particles"][step], result["weights"][step],
                                            previous_estimates)
        estimates.append(previous_estimates)
    estimates = np.array(estimates)
  
    # 6. result graphs (saved in the folder outputs, shown together with the animation)
    mean_error, blackout_error = make_plots(film, observations, result, estimates, config)
    print(f"balls: {config.NUM_BALLS}, particles: {config.N_PARTICLES}, seed: {config.SEED}, "
          f"blackout start: {config.BLACKOUT_START} s")
    print(f"mean error after 2 s: {mean_error:.2f} m, error during blackout: {blackout_error:.2f} m")

    # 7. show the animation
    show_animation(film, observations, result, estimates, config)

if __name__ == "__main__":
    main()

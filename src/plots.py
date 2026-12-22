"""plots.py
Result graphs of the particle filter for the whole run. The animation
shows one step at a time; these graphs show how good the filter was
from start to end.

It makes five graphs:
    1. the true and estimated paths in the box
    2. x and y over time
    3. the distance between estimate and true ball over time
    4. the true and estimated speed over time
    5. the particle cloud at four moments
       (start, just before the camera fails, end of the camera failure, end)
The blackout is shaded grey in the time graphs (2, 3 and 4).

The pictures are saved in the folder "outputs" and open together with
the animation.

 @Author: Shravani Joshi
"""

import os
from itertools import permutations

import numpy as np
import matplotlib.pyplot as plt


def match_to_truth(estimates, true_states):
    """
    The filter does not know which estimate is which ball. For the graphs we
    pair every estimate with the true ball it is closest to.

    Input:
        estimates: estimated balls at every filter step, shape (steps, n, 4)
        true_states: true balls at the same steps, shape (steps, n, 4)

    Output:
        estimates in the same order as the true balls, shape (steps, n, 4)
    """
    number_of_balls = estimates.shape[1]
    matched = np.zeros_like(estimates)
    for step in range(len(estimates)):
        best_pairing, best_distance = None, np.inf
        for pairing in permutations(range(number_of_balls)):
            distance = np.linalg.norm(estimates[step, list(pairing), :2] - true_states[step, :, :2], axis=1).sum()
            if distance < best_distance:
                best_pairing, best_distance = pairing, distance
        matched[step] = estimates[step, list(best_pairing)]
    return matched


def shade_blackout(ax, cfg):
    # grey band where the camera is off
    ax.axvspan(cfg.BLACKOUT_START, cfg.BLACKOUT_START + cfg.BLACKOUT_DURATION,
               color="grey", alpha=0.2, label="camera off")


def make_plots(film, observations, result, estimates, cfg, folder="outputs"):
    """
    Makes all result graphs and saves them as PNG files.

    Input:
        film: true states of all balls, shape (frames, n, 4)
        observations: camera readings, one per frame (array or None)
        result: output of run_filter
        estimates: estimated balls at every filter step, shape (steps, n, 4)
        cfg: the config module
        folder: where to save the pictures
    """
    os.makedirs(folder, exist_ok=True)
    frames = result["frames"]
    times = frames * cfg.DT
    true_states = film[frames]
    matched = match_to_truth(estimates, true_states)
    number_of_balls = estimates.shape[1]
    colours = plt.cm.tab10(np.arange(number_of_balls))

    # camera readings with their times (only frames that have a reading)
    reading_times = [i * cfg.DT for i, r in enumerate(observations) if r is not None]
    readings = [r for r in observations if r is not None]

    # 1. paths in the box
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for i, (t, r) in enumerate(zip(reading_times, readings)):
        ax.scatter(r[:, 0], r[:, 1], s=12, c="#f77f00", alpha=0.6, label="camera readings" if i == 0 else None)
    for ball in range(number_of_balls):
        ax.plot(film[:, ball, 0], film[:, ball, 1], color=colours[ball], lw=2, label=f"true path ball {ball + 1}")
        ax.plot(matched[:, ball, 0], matched[:, ball, 1], "--", color=colours[ball], lw=1.2,
                label=f"estimated path ball {ball + 1}")
    ax.plot([0, cfg.WIDTH, cfg.WIDTH, 0, 0], [0, 0, cfg.HEIGHT, cfg.HEIGHT, 0], "k-")
    ax.set_xlim(-2, cfg.WIDTH + 2)
    ax.set_ylim(-2, cfg.HEIGHT + 2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("True and estimated paths")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "1_paths.png"), dpi=120)

    # 2. x and y over time
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for axis, (ax, name) in enumerate(zip(axes, ["x (m)", "y (m)"])):
        shade_blackout(ax, cfg)
        for i, (t, r) in enumerate(zip(reading_times, readings)):
            ax.scatter([t] * len(r), r[:, axis], s=10, c="#f77f00", alpha=0.6,
                       label="camera readings" if i == 0 else None)
        for ball in range(number_of_balls):
            ax.plot(np.arange(len(film)) * cfg.DT, film[:, ball, axis], color=colours[ball], lw=2,
                    label=f"true ball {ball + 1}")
            ax.plot(times, matched[:, ball, axis], "--", color=colours[ball], lw=1.2,
                    label=f"estimate ball {ball + 1}")
        ax.set_ylabel(name)
    axes[0].set_title("Position over time (grey = camera off)")
    axes[0].legend(fontsize=7, loc="upper right", ncol=2)
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "2_positions_over_time.png"), dpi=120)

    # 3. error over time
    errors = np.linalg.norm(matched[:, :, :2] - true_states[:, :, :2], axis=2)
    fig, ax = plt.subplots(figsize=(9, 4))
    shade_blackout(ax, cfg)
    for ball in range(number_of_balls):
        ax.plot(times, errors[:, ball], color=colours[ball], lw=1.5, label=f"ball {ball + 1}")
    ax.axhline(cfg.SIGMA, color="#f77f00", ls=":", label=f"camera noise sigma = {cfg.SIGMA} m")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("distance estimate to true ball (m)")
    ax.set_title(f"Estimation error (mean after 2 s: {errors[times >= 2].mean():.2f} m)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "3_error_over_time.png"), dpi=120)

    # 4. speed over time
    true_speed = np.linalg.norm(true_states[:, :, 2:], axis=2)
    estimated_speed = np.linalg.norm(matched[:, :, 2:], axis=2)
    fig, ax = plt.subplots(figsize=(9, 4))
    shade_blackout(ax, cfg)
    for ball in range(number_of_balls):
        ax.plot(times, true_speed[:, ball], color=colours[ball], lw=2, label=f"true speed ball {ball + 1}")
        ax.plot(times, estimated_speed[:, ball], "--", color=colours[ball], lw=1.2,
                label=f"estimated speed ball {ball + 1}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (m/s)")
    ax.set_title("True and estimated speed")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "4_speed_over_time.png"), dpi=120)

    # 5. particle cloud at four moments
    moments = [0.0, cfg.BLACKOUT_START - cfg.DT, cfg.BLACKOUT_START + cfg.BLACKOUT_DURATION - cfg.DT,
               times[-1]]
    names = ["start", "just before camera off", "end of camera off", "end"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, moment, name in zip(axes, moments, names):
        step = int(np.argmin(np.abs(times - moment)))
        particles = result["particles"][step]
        ax.scatter(particles[:, :, 0].ravel(), particles[:, :, 1].ravel(), s=1, c="grey", alpha=0.3)
        ax.scatter(true_states[step, :, 0], true_states[step, :, 1], s=80, c="#d62828", label="true balls")
        ax.scatter(estimates[step, :, 0], estimates[step, :, 1], s=120, facecolors="none",
                   edgecolors="#1d4ed8", linewidths=2, label="estimates")
        ax.plot([0, cfg.WIDTH, cfg.WIDTH, 0, 0], [0, 0, cfg.HEIGHT, cfg.HEIGHT, 0], "k-", lw=1)
        ax.set_xlim(-1, cfg.WIDTH + 1)
        ax.set_ylim(-1, cfg.HEIGHT + 1)
        ax.set_aspect("equal")
        ax.set_title(f"{name}\nt = {times[step]:.2f} s", fontsize=10)
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Particle cloud (grey) at four moments")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "5_particle_snapshots.png"), dpi=120)
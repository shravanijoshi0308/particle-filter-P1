"""visualize.py
This file shows the particle filter as an animation.
At every filter step (also during the blackout) it draws:
    red balls:      the real balls (only for comparison, the filter never sees them)
    grey dots:      the particles (all ball guesses of the filter)
    orange crosses: the camera reading, if there is one at this step
    blue rings:     the estimated balls, with arrows for their estimated velocity

Controls:
    slider:       jump to any step
    right / left: one step forward / back
    space:        play / pause

 @Author: Shravani Joshi
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.lines import Line2D


def show_animation(film, observations, result, estimates, config):
    """
    Opens a window with the animation of the particle filter.

    Input:
        film: true states of all balls, shape (frames, n, 4)
        observations: camera readings, one per frame (array or None)
        result: output of run_filter (frames, particles, weights, had_obs)
        estimates: estimated balls at every filter step, shape (steps, n, 4)
        config: the config module
    """
    frames = result["frames"]
    number_of_steps = len(frames)
    number_of_balls = estimates.shape[1]

    fig, ax = plt.subplots(figsize=(7, 7.8))
    plt.subplots_adjust(bottom=0.17, top=0.9)

    # the box: light background, dark walls, brown floor
    ax.set_xlim(-1, config.WIDTH + 1)
    ax.set_ylim(-1.5, config.HEIGHT + 1)
    ax.set_aspect("equal")
    ax.set_facecolor("#f4f7fb")
    ax.plot([0, config.WIDTH, config.WIDTH, 0, 0], [0, 0, config.HEIGHT, config.HEIGHT, 0], color="#333333", lw=2)
    ax.fill_between([0, config.WIDTH], -1.5, 0, color="#b08968")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    # one drawing object per thing we show; they get new positions at every step
    particle_dots = ax.scatter([], [], s=3, c="#8a8a8a", alpha=0.35, label="particles (guesses)")
    ball_trails = [ax.plot([], [], color="#d62828", alpha=0.25, lw=1)[0] for _ in range(number_of_balls)]
    real_balls = ax.scatter([], [], s=320, c="#d62828", edgecolors="#7a0f0f", linewidths=1.5,
                            zorder=3, label="real balls")
    # small white spot on each ball, so it looks round and shiny (3D look)
    ball_shine = ax.scatter([], [], s=45, c="white", alpha=0.8, zorder=4)
    camera_dots = ax.scatter([], [], s=90, c="#f77f00", marker="x", linewidths=2.5,
                             zorder=5, label="camera reading")
    estimate_rings = ax.scatter([], [], s=420, facecolors="none", edgecolors="#1d4ed8",
                                linewidths=2.5, zorder=6, label="filter estimate")
    velocity_arrows = ax.quiver(np.zeros(number_of_balls), np.zeros(number_of_balls),
                                np.zeros(number_of_balls), np.zeros(number_of_balls),
                                color="#1d4ed8", angles="xy", scale_units="xy", scale=2,
                                width=0.006, zorder=7)
        # legend with fixed symbol sizes, so the symbols do not overlap
    legend_symbols = [
        Line2D([], [], linestyle="", marker="o", markersize=4, color="#8a8a8a", label="particles (guesses)"),
        Line2D([], [], linestyle="", marker="o", markersize=11, color="#d62828",
               markeredgecolor="#7a0f0f", label="real balls"),
        Line2D([], [], linestyle="", marker="x", markersize=9, markeredgewidth=2.5,
               color="#f77f00", label="camera reading"),
        Line2D([], [], linestyle="", marker="o", markersize=12, markerfacecolor="none",
               markeredgecolor="#1d4ed8", markeredgewidth=2.5, label="filter estimate"),
    ]
    ax.legend(handles=legend_symbols, loc="upper right", fontsize=8, framealpha=0.9,
              labelspacing=1.1, borderpad=0.8)
    
    def draw_step(step):
        step = int(step)
        frame = frames[step]
        time = frame * config.DT

        # particles: every ball guess of every particle
        particles = result["particles"][step]
        particle_dots.set_offsets(particles[:, :, :2].reshape(-1, 2))

        # real balls, with a short trail of where they were in the last second
        positions = film[frame][:, :2]
        real_balls.set_offsets(positions)
        ball_shine.set_offsets(positions + np.array([-0.35, 0.35]))
        start = max(0, frame - int(1.0 / config.DT))
        for ball in range(number_of_balls):
            ball_trails[ball].set_data(film[start:frame + 1, ball, 0], film[start:frame + 1, ball, 1])

        # camera reading, only if there was one at this step
        reading = observations[frame]
        if reading is not None:
            camera_dots.set_offsets(reading)
        else:
            camera_dots.set_offsets(np.empty((0, 2)))

        # estimates with velocity arrows
        estimate = estimates[step]
        estimate_rings.set_offsets(estimate[:, :2])
        velocity_arrows.set_offsets(estimate[:, :2])
        velocity_arrows.set_UVC(estimate[:, 2], estimate[:, 3])

        # title: time and whether the camera is working
        in_blackout = config.BLACKOUT_START <= time < config.BLACKOUT_START + config.BLACKOUT_DURATION
        if in_blackout:
            status, colour = "CAMERA OFF - filter only predicts", "#d62828"
        elif reading is not None:
            status, colour = "camera reading - filter updates", "#1b7a1b"
        else:
            status, colour = "waiting for next reading - filter predicts", "#333333"
        ax.set_title(f"t = {time:5.2f} s   (step {step})\n{status}", color=colour, fontsize=11)
        fig.canvas.draw_idle()

    # slider to jump to any step
    slider_area = fig.add_axes([0.15, 0.05, 0.7, 0.03])
    slider = Slider(slider_area, "step", 0, number_of_steps - 1, valinit=0, valstep=1)
    slider.on_changed(draw_step)
    fig.text(0.5, 0.01, "space: play / pause    right / left: one step", ha="center", fontsize=8, color="#555555")

    # play / pause with a timer
    timer = fig.canvas.new_timer(interval=50)
    playing = {"on": False}

    def next_step():
        slider.set_val((slider.val + 1) % number_of_steps)

    timer.add_callback(next_step)

    def on_key(event):
        if event.key == "right":
            slider.set_val(min(slider.val + 1, number_of_steps - 1))
        elif event.key == "left":
            slider.set_val(max(slider.val - 1, 0))
        elif event.key == " ":
            if playing["on"]:
                timer.stop()
            else:
                timer.start()
            playing["on"] = not playing["on"]

    fig.canvas.mpl_connect("key_press_event", on_key)

    draw_step(0)
    plt.show()
    return fig, slider

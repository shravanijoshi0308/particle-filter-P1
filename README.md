# Portfolio Exam 1: Sensor Fusion: Particle Filter

Reasoning and Decision Making under Uncertainty, Winter 2026/27  
Prof. Dr. Frank Deinzer, Technical University of Applied Sciences Würzburg-Schweinfurt

Author: Shravani Joshi  
Matriculation No.: 10012627

## What this project does

This project implements the Particle Filter that estimates the position and velocity of multiple balls that are thrown at the same time inside a closed 50 m x 50 m box.
The balls fly under gravity, bounce off all four walls (losing speed at every
bounce) and finally come to rest on the floor.

A bad camera watches them. The observations it provides are noisy, the balls come in random
order, readings only arrive every few frames, and for one stretch of time the
camera is off completely.

The filter estimates the position and velocity of every ball from these
camera readings only, also while the camera is off.

## Language and dependencies

- Language: Python 3.11 or newer (tested with Python 3.14.6 and 3.11.15)
- Packages: `numpy`, `matplotlib` (listed in `requirements.txt`)

Install the packages:

```bash
pip install -r requirements.txt
```

## How to run

From the project folder:

```bash
python main.py
```

This runs everything and opens:

- an animation window of the filter
- five result graphs (also saved as PNG files in the folder `outputs/`)

Animation controls:

| Key / control | Action |
|---|---|
| space | play / pause |
| right / left arrow | one filter step forward / back |
| slider | jump to any filter step |

What the animation shows:

| Symbol | Meaning |
|---|---|
| red balls (with trail) | the real balls (only for comparison, the filter never sees them) |
| grey dots | the particles (all guesses of the filter) |
| orange crosses | the camera reading at this step, if there is one |
| blue rings + arrows | the estimated balls and their estimated velocity |

The title says what the filter is doing at that moment: updating with a
camera reading, only predicting between readings, or only predicting because
the camera is off.

## Parameters

All parameters (number of balls, camera noise, blackout start and length,
number of particles, ...) are in **`config.py`**. Change a value there and
run `python main.py` again.
Set `SIMILAR_LAUNCH = True` to launch all balls almost the same way.

## How the filter works

- **Joint state:** one particle is a guess for all n balls at once, `[x, y, vx, vy]` per ball, so one particle has shape `(n, 4)` and all particles together have shape `(N, n, 4)`.
- **Transition model:** each ball moves with the same physics as the real balls (gravity, bounces with e, resting below v_min) plus a small random push. Resting balls get no random push.
- **Evaluation model:** the camera dots come in random order, so every pairing of balls and dots (n!) is scored with a Gaussian and the scores are averaged.
- **Camera off:** when the camera is off there is no update, the filter only predicts, so the cloud spreads.
- **Finding n balls:** all ball guesses go into one pile, and weighted k-means splits it into n groups. The weighted middle of each group is one estimate. The balls look the same, so when two balls are close or were launched in a similar way, their estimates can swap.

## Results 

`python main.py` prints the mean error after the first 2 s and the mean error
during the blackout. All runs use seed 42 and 2000 particles unless stated.
For comparison, a raw camera reading is on average 3.76 m away from the true
ball (σ·√(π/2) with σ = 3 m).

These results were measured with FILTER_EVERY = 5. With the default 1, the numbers are almost the same (3.31 m instead of 3.27 m).

| Setting | Mean error after 2 s | Error during blackout |
|---|---|---|
| 2 balls (defaults, blackout 8 to 10 s) | 3.27 m | 2.84 m |
| 1 ball | 2.28 m | 3.07 m |
| 3 balls | 3.62 m | 4.76 m |
| 3 balls, 5000 particles | 3.83 m | 6.04 m |
| 2 balls, blackout early (3 to 5 s) | 3.49 m | 12.55 m |
| 2 balls, blackout longer (8 to 11 s) | 2.48 m | 4.60 m |
| 2 balls, blackout late (14 to 16 s) | 3.02 m | 1.24 m |

What I observed:

- More balls give a larger error, because each particle has to guess more numbers at once.
- 5000 particles gave a cleaner start (highest error about 17 m instead of 38 m), but not a lower average in this run.
- When the camera fails matters most. At 3 s the filter had not yet separated the two balls, so the error grew to about 24 m. At 14 s the balls are slow and low, and 2 s without the camera is easy to predict.
- A longer blackout gives a larger error during it. After the camera comes back, the error drops again within a few readings.

## Project structure

```
README.md
requirements.txt
config.py                  all parameters
main.py                    runs everything
src/
    simulation.py          real balls: flying, bouncing, resting
    sensor.py              camera: noise, random order, reading times, blackout
    initialization.py      first particles, spread over the whole box
    motion_model.py        predict: moves all particles with the same physics + noise
    observation_model.py   update: scores particles, trying every pairing of balls and dots
    particle_filter.py     the filter loop: predict, update, resample
    estimation.py          finds the n balls in the particle cloud (weighted k-means)
    visualize.py           animation of every filter step
    plots.py               result graphs
```

## Use of AI tools

- Claude (Anthropic) was used for explanations, hints, debugging and parts of the code.

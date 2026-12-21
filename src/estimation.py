"""
This file finds the n ball estimates in the particle cloud and give one final answer per ball.
    particles: all guesses, shape (N, n, 4)
    weights: weight of every particle, shape (N,)
    all_guesses: every ball guess from every particle, shape (N * n, 4)
    guess_weights: weight of every ball guess
    number_of_balls: number of balls n
    previous_estimates: last step's estimates (n, 4), or None at the first step
    ball_estimates: the final answer, one [x, y, vx, vy] per ball

 @Author: Shravani Joshi
"""
import numpy as np

def squared_distance(all_guesses, point):
    # squared distance from every guess to one point, using only x and y
    dx = all_guesses[:, 0] - point[0]
    dy = all_guesses[:, 1] - point[1]
    return dx ** 2 + dy ** 2

def make_pile(particles, weights):
    n_balls = particles.shape[1]
    # flatten particles and balls into one long list of [x, y, vx, vy]
    all_guesses = particles.reshape(-1, 4).astype(np.float64)
    # each ball guess gets the weight of the particle it came from
    point_weight = np.repeat(weights, n_balls)
    return all_guesses, point_weight


def start_centers(all_guesses, point_w, n_balls, previous=None):
    if previous is not None:
        return previous.copy()
    # first step: the best guess becomes the first starting point
    starting_point = [all_guesses[np.argmax(point_w)]]
    for _ in range(n_balls - 1):
        # how far every guess is from its nearest starting point so far
        distance = squared_distance(all_guesses, starting_point[0])
        for point in starting_point[1:]:
            distance = np.minimum(distance, squared_distance(all_guesses, point))
        # next starting point: a good guess that is far from the others
        starting_point.append(all_guesses[np.argmax(distance * point_w)])
    return np.array(starting_point)


def estimate_balls(particles, weights, previous_estimates=None, number_of_rounds=10):
    number_of_balls = particles.shape[1]
    all_guesses, guess_weights = make_pile(particles, weights)
    ball_estimates = start_centers(all_guesses, guess_weights, number_of_balls, previous_estimates)
    for _ in range(number_of_rounds):
        # distance from every guess to every ball estimate: one column per ball
        distance = np.zeros((len(all_guesses), number_of_balls))
        for ball in range(number_of_balls):
            distance[:, ball] = squared_distance(all_guesses, ball_estimates[ball])
        # every guess joins the ball estimate it is closest to
        closest_ball = distance.argmin(axis=1)

        # every ball estimate moves to the weighted middle of its group
        for ball in range(number_of_balls):
            belongs_to_ball = closest_ball == ball
            group_guesses = all_guesses[belongs_to_ball]
            group_weights = guess_weights[belongs_to_ball]
            # skip a ball whose group is empty (nothing to average)
            if group_weights.sum() > 0:
                ball_estimates[ball] = np.average(group_guesses, axis=0, weights=group_weights)

    return ball_estimates
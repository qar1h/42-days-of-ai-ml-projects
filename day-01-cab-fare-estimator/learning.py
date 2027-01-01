"""How the model learns: guess, measure the error, work out which way to adjust, adjust, repeat.

This file knows nothing about cabs. It works with:
    inputs   a table of numbers, with one row per example and one column per input.
             The first column is all ones, so its weight is the starting amount.
    weights  one number per column. These are what the model learns.
    answers  the right answer for each example.
"""

import numpy as np

LEARNING_RATE = 0.1
MAX_STEPS = 1000
SMALLEST_USEFUL_IMPROVEMENT = 0.0001


def make_guesses(inputs, weights):
    """Guess the answer for every example at once.

    guess = weight0 * 1 + weight1 * input1 + weight2 * input2 + ...

    The @ sign (matrix multiplication) does this sum for every row.
    """
    return inputs @ weights


def measure_loss(guesses, answers):
    """Return the mean squared error: one number for how wrong the guesses are.

    loss = average of (guess - answer) squared

    Squaring makes big errors count much more than small ones.
    """
    errors = guesses - answers
    return np.mean(errors**2)


def find_gradient(inputs, guesses, answers):
    """Return the slope of the loss for each weight: which way is uphill, and how steep.

    slope for one weight = 2 * average of (error * that weight's input)

    In everyday words: every example has a say in which way a weight should move.
    Its say is error * input, and either one can be below 0. We add up what all the
    examples say. If the total is above 0, the weight should go down. If it is below
    0, the weight should go up. The further the total is from 0, the steeper the slope.
    """
    errors = guesses - answers
    # inputs.T has one row per weight, so @ adds up error * input for each weight.
    return 2 * (inputs.T @ errors) / len(answers)


def train_weights(
    inputs, answers, learning_rate=LEARNING_RATE, max_steps=MAX_STEPS, stop_early=True
):
    """Learn the weights by gradient descent.

    Return the weights, and the loss before training and after every step.
    """
    weights = np.zeros(inputs.shape[1])
    guesses = make_guesses(inputs, weights)
    losses = [measure_loss(guesses, answers)]

    for _ in range(max_steps):
        # Work out which way to adjust.
        gradient = find_gradient(inputs, guesses, answers)
        # Adjust. The gradient points uphill, so subtracting it takes us downhill.
        weights = weights - learning_rate * gradient
        # Guess again, and measure the error again.
        guesses = make_guesses(inputs, weights)
        losses.append(measure_loss(guesses, answers))

        # Stop when a step barely helps. If the loss went up, this is negative,
        # which means trouble and not that training has settled.
        improvement = losses[-2] - losses[-1]
        if stop_early and 0 <= improvement < SMALLEST_USEFUL_IMPROVEMENT:
            break

    return weights, losses


def average_miss(guesses, answers):
    """Return how far off the guesses are on average, ignoring too high or too low."""
    return np.mean(np.abs(guesses - answers))

"""Tests for learning.py, using numbers small enough to check by hand."""

import numpy as np
import pytest

import learning


def test_guess_is_starting_amount_plus_each_input_times_its_weight():
    inputs = np.array([[1, 2], [1, 5]])
    weights = np.array([4, 3])

    # 4 + 3 * 2 = 10 and 4 + 3 * 5 = 19
    assert list(learning.make_guesses(inputs, weights)) == [10, 19]


def test_loss_is_the_average_squared_error():
    guesses = np.array([10, 20])
    answers = np.array([12, 17])

    # The errors are -2 and 3, so the loss is (4 + 9) / 2.
    assert learning.measure_loss(guesses, answers) == 6.5


def test_average_miss_ignores_the_direction_of_the_error():
    guesses = np.array([10, 20])
    answers = np.array([12, 17])

    # The misses are 2 and 3.
    assert learning.average_miss(guesses, answers) == 2.5


def test_gradient_matches_really_nudging_each_weight():
    """Move one weight a tiny bit each way and see how steeply the loss changes."""
    inputs = np.array([[1, 0.5, -1.0], [1, 2.0, 0.3], [1, -1.5, 0.8], [1, 0.1, 2.0]])
    answers = np.array([3.0, 8.0, -2.0, 5.0])
    weights = np.array([0.7, -1.2, 2.5])
    nudge = 0.0001

    def loss_with(some_weights):
        return learning.measure_loss(learning.make_guesses(inputs, some_weights), answers)

    gradient = learning.find_gradient(inputs, learning.make_guesses(inputs, weights), answers)

    for position in range(3):
        change = np.zeros(3)
        change[position] = nudge
        slope = (loss_with(weights + change) - loss_with(weights - change)) / (2 * nudge)
        assert gradient[position] == pytest.approx(slope, rel=1e-6)


def test_first_step_matches_the_sum_done_by_hand():
    inputs = np.array([[1, 1], [1, 3]])
    answers = np.array([2, 4])

    weights, losses = learning.train_weights(inputs, answers, learning_rate=0.1, max_steps=1)

    # With weights of 0 both guesses are 0, so the errors are -2 and -4.
    # Loss before training: (4 + 16) / 2 = 10
    # Gradient: 2 * (-2 - 4) / 2 = -6 and 2 * (-2 * 1 - 4 * 3) / 2 = -14
    # New weights: 0 - 0.1 * -6 = 0.6 and 0 - 0.1 * -14 = 1.4
    # New guesses: 2.0 and 4.8, so the new loss is (0 + 0.64) / 2 = 0.32
    assert weights == pytest.approx([0.6, 1.4])
    assert losses == pytest.approx([10, 0.32])


def test_training_finds_4_dollars_plus_3_a_mile():
    miles = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])  # Already centred on 0, like scaled inputs.
    inputs = np.column_stack([np.ones(5), miles])
    fares = np.array([-2.0, 1.0, 4.0, 7.0, 10.0])

    weights, _ = learning.train_weights(inputs, fares)

    assert weights == pytest.approx([4, 3], abs=0.05)


def test_training_stops_at_the_first_step_that_barely_helps():
    inputs = np.ones((2, 1))
    answers = np.array([5.0, 7.0])

    _, losses = learning.train_weights(inputs, answers)

    improvements = -np.diff(losses)
    assert 0 <= improvements[-1] < 0.0001
    assert all(improvements[:-1] >= 0.0001)


def test_early_stop_can_be_turned_off():
    inputs = np.ones((2, 1))
    already_perfect = np.array([0.0, 0.0])

    _, losses = learning.train_weights(inputs, already_perfect, max_steps=25, stop_early=False)

    assert len(losses) == 26  # The loss before training, then one for each step.


def test_rising_loss_does_not_count_as_settled():
    inputs = np.ones((2, 1))
    answers = np.array([5.0, 7.0])

    _, losses = learning.train_weights(inputs, answers, learning_rate=1.5, max_steps=20)

    assert len(losses) == 21
    assert losses[-1] > losses[0]

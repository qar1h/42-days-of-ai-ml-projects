"""Turn trip details into model inputs, predict fares, and save and load the model.

Training and estimating both use this file, so a trip is always treated the same way.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from learning import make_guesses

MODEL_FILE = Path(__file__).resolve().parent / "model" / "fare_model.json"
PREDICTS = "meter fare in dollars, standard city rate"
INPUT_NAMES = ["distance_miles", "passengers", "hour_sine", "hour_cosine", "weekend"]

SATURDAY = 5  # Days are numbered from Monday (0) to Sunday (6).


def make_inputs(distance_miles, passengers, hour, day_of_week):
    """Turn the facts of a trip into the five inputs, with one row per trip.

    Give single values for one trip, or columns of values for many trips.
    The order is the one in INPUT_NAMES.
    """
    # 23:00 and 00:00 are only an hour apart, but the numbers 23 and 0 look far apart.
    # So we place the hour on a round 24-hour clock face and use the position of the
    # hand: how far across (sine) and how far up (cosine). There, 23 sits next to 0.
    clock_angle = 2 * np.pi * hour / 24
    is_weekend = np.where(day_of_week >= SATURDAY, 1, 0)
    return np.column_stack(
        [distance_miles, passengers, np.sin(clock_angle), np.cos(clock_angle), is_weekend]
    )


def measure_scale(inputs):
    """Return the average and the spread (standard deviation) of each input."""
    averages = inputs.mean(axis=0)
    spreads = inputs.std(axis=0)
    # An input that never changes has no spread, and we can't divide by 0. We compare
    # its highest and lowest values because rounding can make its spread just above 0.
    never_changes = inputs.max(axis=0) == inputs.min(axis=0)
    spreads[never_changes] = 1
    return averages, spreads


def scale_inputs(inputs, averages, spreads):
    """Bring every input to a similar size, and add the column of ones.

    Use the averages and spreads of the learning trips for every trip, old or new.
    """
    scaled = (inputs - averages) / spreads
    ones = np.ones(len(inputs))
    return np.column_stack([ones, scaled])


@dataclass
class FareModel:
    """Everything needed to predict a fare, and how good the predictions are."""

    averages: np.ndarray  # The average of each input, for scaling.
    spreads: np.ndarray  # The spread of each input, for scaling.
    weights: np.ndarray  # The starting amount first, then one weight for each input.
    average_miss: float  # In dollars, on trips the model has not seen.


def predict_fares(model, inputs):
    """Return the fare the model predicts for each row of inputs."""
    return make_guesses(scale_inputs(inputs, model.averages, model.spreads), model.weights)


class ModelError(Exception):
    """The saved model can't be used. The text tells the user what to do."""


def save_model(model, trained_on, model_file):
    """Save the model as JSON, a text format that people can read too."""
    contents = {
        "predicts": PREDICTS,
        "trained_on": trained_on,
        "average_miss": float(model.average_miss),
        "starting_amount": float(model.weights[0]),
        "inputs": [
            {"name": name, "average": average, "spread": spread, "weight": weight}
            for name, average, spread, weight in zip(
                INPUT_NAMES,
                model.averages.tolist(),
                model.spreads.tolist(),
                model.weights[1:].tolist(),
            )
        ],
    }
    model_file.parent.mkdir(parents=True, exist_ok=True)
    # Without newline="\n", Windows would end each line differently, and Git could
    # report a change when no number has changed.
    with open(model_file, "w", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(contents, indent=2) + "\n")


def load_model(model_file):
    """Load a saved model, and check that it is one this program can use."""
    try:
        contents = json.loads(model_file.read_text(encoding="utf-8"))
        return read_contents(contents)
    except FileNotFoundError:
        raise ModelError("There is no trained model yet. Run this first: uv run train.py")
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        raise ModelError("The saved model can't be read. Run this again: uv run train.py")


def read_contents(contents):
    """Turn the contents of a model file into a FareModel, or raise an error."""
    if contents["predicts"] != PREDICTS or "trained_on" not in contents:
        raise ValueError("this is not a fare model")
    inputs = contents["inputs"]
    # In another order, each weight would be used for the wrong input.
    if [one_input["name"] for one_input in inputs] != INPUT_NAMES:
        raise ValueError("the inputs are not the ones we expect")

    weights = [contents["starting_amount"]] + [one_input["weight"] for one_input in inputs]
    model = FareModel(
        averages=read_numbers([one_input["average"] for one_input in inputs]),
        spreads=read_numbers([one_input["spread"] for one_input in inputs]),
        weights=read_numbers(weights),
        average_miss=read_numbers([contents["average_miss"]])[0],
    )
    if any(model.spreads <= 0):
        raise ValueError("a spread must be more than 0")
    if model.average_miss < 0:
        raise ValueError("an average miss can't be less than 0")
    return model


def read_numbers(values):
    """Return the values as an array, or raise an error if one isn't an ordinary number."""
    for value in values:
        # type() is stricter than isinstance(), which would accept True as a number.
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{value!r} is not an ordinary number")
    return np.array(values, dtype=float)

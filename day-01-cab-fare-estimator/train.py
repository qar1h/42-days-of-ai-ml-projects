"""Train the fare model and score it on trips it has not seen."""

import sys

import numpy as np

from charts import (
    CHARTS_FOLDER,
    RATES_TO_COMPARE,
    draw_learning_rates,
    draw_predicted_vs_real,
    draw_training_error,
)
from download import DATA_FILE
from fare_model import (
    MODEL_FILE,
    FareModel,
    make_inputs,
    measure_scale,
    predict_fares,
    save_model,
    scale_inputs,
)
from learning import average_miss, make_guesses, train_weights
from trips import TripDataError, clean_trips, read_trips, split_trips

TRIPS_IN_CHART = 5000  # Half a million dots would be one solid blob.


def print_count(label, count):
    print(f"{label:<41}{count:>10,}")


def print_miss(method, miss):
    dollars = f"${miss:.2f}"
    print(f"{method:<41}{dollars:>10}")


def print_gap(our_miss, exact_miss):
    percent_apart = abs(our_miss - exact_miss) / exact_miss * 100
    print(f"\nThe last two average misses are {percent_apart:.2f}% apart.")
    print("Either one can be slightly lower: both methods aim for the smallest")
    print("squared error, not the smallest average miss.")


def prepare_trips(data_file):
    """Read, clean and split the trips, printing the counts along the way."""
    all_trips = read_trips(data_file)
    print_count("Trips in the file", len(all_trips))

    kept_trips, dropped = clean_trips(all_trips)
    print("\nDropped, by the first reason that applies:")
    for reason, count in dropped.items():
        print_count(f"  {reason}", count)

    learning_trips, kept_aside_trips = split_trips(kept_trips)
    print()
    print_count("Trips kept", len(kept_trips))
    print_count("  For learning", len(learning_trips))
    print_count("  Kept aside for the score", len(kept_aside_trips))
    if len(learning_trips) == 0:
        raise TripDataError("There are not enough usable trips to learn from.")
    return learning_trips, kept_aside_trips


def score_average_fare(learning_trips, kept_aside_trips):
    """Score the simplest method: guess the learning trips' average fare every time."""
    average_fare = learning_trips["fare"].mean()
    return average_miss(average_fare, kept_aside_trips["fare"])


def distance_only(trips):
    return trips[["distance_miles"]].to_numpy()


def all_inputs(trips):
    pickup = trips["pickup_time"].dt
    return make_inputs(
        trips["distance_miles"], trips["passengers"], pickup.hour, pickup.day_of_week
    )


def scale_both(choose_inputs, learning_trips, kept_aside_trips):
    """Return the scaled inputs of both groups, and the averages and spreads used.

    The averages and spreads come from the learning trips only.
    choose_inputs is the function that picks the inputs: distance_only or all_inputs.
    """
    learning_inputs = choose_inputs(learning_trips)
    kept_aside_inputs = choose_inputs(kept_aside_trips)
    averages, spreads = measure_scale(learning_inputs)
    return (
        scale_inputs(learning_inputs, averages, spreads),
        scale_inputs(kept_aside_inputs, averages, spreads),
        averages,
        spreads,
    )


def train_and_score(choose_inputs, learning_trips, kept_aside_trips):
    """Learn from the learning trips, then score the guesses for the kept-aside trips.

    Return the trained model, which includes its score, and the loss at every step.
    """
    learning_inputs, kept_aside_inputs, averages, spreads = scale_both(
        choose_inputs, learning_trips, kept_aside_trips
    )
    weights, losses = train_weights(learning_inputs, learning_trips["fare"].to_numpy())
    guesses = make_guesses(kept_aside_inputs, weights)
    miss = average_miss(guesses, kept_aside_trips["fare"].to_numpy())
    return FareModel(averages, spreads, weights, miss), losses


def score_exact_solution(learning_trips, kept_aside_trips):
    """Score NumPy's exact solution, to check that our own training got close to it.

    This is a check only. The exact weights are used for this score and thrown away.
    """
    learning_inputs, kept_aside_inputs, _, _ = scale_both(
        all_inputs, learning_trips, kept_aside_trips
    )
    exact_weights = np.linalg.lstsq(learning_inputs, learning_trips["fare"].to_numpy())[0]
    guesses = make_guesses(kept_aside_inputs, exact_weights)
    return average_miss(guesses, kept_aside_trips["fare"].to_numpy())


def compare_learning_rates(learning_trips):
    """Train for exactly 25 steps at each rate, and return the losses for each.

    This is for the chart only. The weights are thrown away.
    """
    inputs = all_inputs(learning_trips)
    scaled_inputs = scale_inputs(inputs, *measure_scale(inputs))
    fares = learning_trips["fare"].to_numpy()
    losses_by_rate = {}
    for rate in RATES_TO_COMPARE:
        _, losses_by_rate[rate] = train_weights(
            scaled_inputs, fares, learning_rate=rate, max_steps=25, stop_early=False
        )
    return losses_by_rate


def draw_charts(model, losses, learning_trips, kept_aside_trips, charts_folder):
    draw_training_error(losses, charts_folder)
    draw_learning_rates(compare_learning_rates(learning_trips), charts_folder)

    # The kept-aside trips are already shuffled, so the first ones are a fair sample.
    sample = kept_aside_trips[:TRIPS_IN_CHART]
    draw_predicted_vs_real(
        sample["fare"].to_numpy(),
        predict_fares(model, all_inputs(sample)),
        len(kept_aside_trips),
        charts_folder,
    )


def main(data_file, model_file, charts_folder):
    """Run the command and return its exit code: 0 if it worked, 1 if not."""
    try:
        learning_trips, kept_aside_trips = prepare_trips(data_file)
    except TripDataError as problem:
        print(problem, file=sys.stderr)
        return 1

    both_groups = (learning_trips, kept_aside_trips)
    average_fare_miss = score_average_fare(*both_groups)
    distance_model, distance_losses = train_and_score(distance_only, *both_groups)
    our_model, our_losses = train_and_score(all_inputs, *both_groups)
    exact_miss = score_exact_solution(*both_groups)

    print()
    print_count("Learning steps, distance only", len(distance_losses) - 1)
    print_count("Learning steps, all inputs", len(our_losses) - 1)
    print("\nAverage miss on the kept-aside trips:")
    print_miss("  Always guess the average fare", average_fare_miss)
    print_miss("  Distance only, our training", distance_model.average_miss)
    print_miss("  All inputs, our training", our_model.average_miss)
    print_miss("  All inputs, NumPy's exact solution", exact_miss)
    print_gap(our_model.average_miss, exact_miss)

    save_model(our_model, data_file.name, model_file)
    print(f"\nThe trained model is saved here: {model_file}")
    draw_charts(our_model, our_losses, learning_trips, kept_aside_trips, charts_folder)
    print(f"The charts are saved here: {charts_folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main(DATA_FILE, MODEL_FILE, CHARTS_FOLDER))

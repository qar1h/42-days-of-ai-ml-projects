"""Estimate the meter fare of one trip with the saved model."""

import argparse
import sys

from fare_model import MODEL_FILE, ModelError, load_model, make_inputs, predict_fares

# A day's place in this list is its number in the model: Monday is 0 and Sunday is 6.
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class InputError(Exception):
    """Something typed can't be used. The text tells the user how to fix it."""


def read_options(arguments):
    """Return the four options as the user typed them.

    They stay as text here. We check them ourselves, to give clearer messages.
    """
    parser = argparse.ArgumentParser(description="Estimate the meter fare of one taxi trip.")
    parser.add_argument("--distance", required=True, help="miles, from 0.1 to 30")
    parser.add_argument("--day", required=True, help="day of the week, such as friday or fri")
    parser.add_argument("--hour", required=True, help="hour of pickup, from 0 to 23")
    parser.add_argument("--passengers", required=True, help="from 1 to 6")
    return parser.parse_args(arguments)


def read_distance(typed):
    try:
        distance = float(typed)
    except ValueError:
        distance = None
    # "nan" and "inf" count as numbers in Python, but neither is between 0.1 and 30.
    if distance is None or not 0.1 <= distance <= 30:
        raise InputError(f"Distance must be a number from 0.1 to 30 miles. You typed: {typed}")
    return distance


def read_day(typed):
    """Return the day's number, from Monday (0) to Sunday (6)."""
    day = typed.strip().capitalize()
    for number, name in enumerate(DAYS):
        if day in (name, name[:3]):
            return number
    raise InputError(
        f"Day must be a day of the week, such as friday or fri. You typed: {typed}"
    )


def read_whole_number(typed, lowest, highest):
    """Return the number, or None if it isn't a whole number in the range."""
    try:
        number = int(typed)
    except ValueError:
        return None
    return number if lowest <= number <= highest else None


def read_hour(typed):
    hour = read_whole_number(typed, 0, 23)
    if hour is None:
        raise InputError(
            f"Hour must be a whole number from 0 to 23, such as 18 for 6 pm. You typed: {typed}"
        )
    return hour


def read_passengers(typed):
    passengers = read_whole_number(typed, 1, 6)
    if passengers is None:
        raise InputError(f"Passengers must be a whole number from 1 to 6. You typed: {typed}")
    return passengers


def with_unit(number, unit):
    """Write a number with its unit: "1 mile", "2.5 miles"."""
    return f"{number:g} {unit}" if number == 1 else f"{number:g} {unit}s"


def print_estimate(fare, average_miss, distance, day, hour, passengers):
    miles = with_unit(distance, "mile")
    people = with_unit(passengers, "passenger")
    print(f"Estimated meter fare: ${fare:.2f}")
    print(f"Trip: {miles}, {DAYS[day]}, {hour:02}:00, {people}")
    print(f"On trips it had not seen, the model was off by ${average_miss:.2f} on average.")
    print("Meter fare only: tips, tolls, taxes and surcharges are not included.")
    print("Standard city rate only: not for airport flat fares.")


def main(arguments, model_file):
    """Run the command and return its exit code: 0 if it worked, 1 if not."""
    typed = read_options(arguments)
    try:
        distance = read_distance(typed.distance)
        day = read_day(typed.day)
        hour = read_hour(typed.hour)
        passengers = read_passengers(typed.passengers)
        model = load_model(model_file)
    except (InputError, ModelError) as problem:
        print(problem, file=sys.stderr)
        return 1

    fare = predict_fares(model, make_inputs(distance, passengers, hour, day))[0]
    print_estimate(fare, model.average_miss, distance, day, hour, passengers)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], MODEL_FILE))

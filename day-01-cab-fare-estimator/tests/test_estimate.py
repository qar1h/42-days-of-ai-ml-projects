"""Tests for the estimate.py command, using a made-up model with easy prices."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import estimate
import fare_model


@pytest.fixture
def model_file(tmp_path):
    """Save a model that charges prices we can add up by hand.

    $4 to start + $3 a mile + $0.50 a passenger + $2 at the weekend, and the hour adds
    $1 at 18:00 and takes off $1 at 6:00.
    """
    model = fare_model.FareModel(
        averages=np.zeros(5),
        spreads=np.ones(5),
        weights=np.array([4.0, 3.0, 0.5, -1.0, 0.0, 2.0]),
        average_miss=2.8426,
    )
    path = tmp_path / "fare_model.json"
    fare_model.save_model(model, "trips.parquet", path)
    return path


def type_options(distance="3", day="friday", hour="18", passengers="2"):
    """The command's options, as the user would type them."""
    return [
        "--distance", distance, "--day", day, "--hour", hour, "--passengers", passengers
    ]


def test_estimate_prints_the_fare_and_its_limits(model_file, capsys):
    exit_code = estimate.main(type_options(), model_file)

    assert exit_code == 0
    # $4 + $3 x 3 miles + $0.50 x 2 passengers + $1 for 18:00 = $15
    assert capsys.readouterr().out == """\
Estimated meter fare: $15.00
Trip: 3 miles, Friday, 18:00, 2 passengers
On trips it had not seen, the model was off by $2.84 on average.
Meter fare only: tips, tolls, taxes and surcharges are not included.
Standard city rate only: not for airport flat fares.
"""


@pytest.mark.parametrize(
    "options, fare_line, trip_line",
    [
        (
            # $4 + $3 + $0.50 + $2 for the weekend - $1 for 6:00
            {"distance": "1", "day": "SUN", "hour": "6", "passengers": "1"},
            "Estimated meter fare: $8.50",
            "Trip: 1 mile, Sunday, 06:00, 1 passenger",
        ),
        (
            # $4 + $7.50 + $1.50
            {"distance": "2.5", "day": "Mon", "hour": "0", "passengers": "3"},
            "Estimated meter fare: $13.00",
            "Trip: 2.5 miles, Monday, 00:00, 3 passengers",
        ),
        (
            # $4 + $30 + $1 + $1
            {"distance": "1e1", "day": " Friday "},
            "Estimated meter fare: $36.00",
            "Trip: 10 miles, Friday, 18:00, 2 passengers",
        ),
    ],
)
def test_estimate_for_other_trips(model_file, capsys, options, fare_line, trip_line):
    exit_code = estimate.main(type_options(**options), model_file)

    assert exit_code == 0
    assert capsys.readouterr().out.splitlines()[:2] == [fare_line, trip_line]


@pytest.mark.parametrize(
    "options",
    [
        {"distance": "0.1"},
        {"distance": "30"},
        {"hour": "0"},
        {"hour": "23"},
        {"passengers": "1"},
        {"passengers": "6"},
    ],
)
def test_both_ends_of_every_range_are_accepted(model_file, options):
    assert estimate.main(type_options(**options), model_file) == 0


@pytest.mark.parametrize(
    "typed, full_name",
    [
        ("mon", "Monday"), ("tue", "Tuesday"), ("wed", "Wednesday"), ("thu", "Thursday"),
        ("fri", "Friday"), ("sat", "Saturday"), ("sun", "Sunday"), ("WEDNESDAY", "Wednesday"),
    ],
)
def test_every_day_is_understood(model_file, capsys, typed, full_name):
    assert estimate.main(type_options(day=typed), model_file) == 0
    assert f", {full_name}, " in capsys.readouterr().out


DISTANCE_MESSAGE = "Distance must be a number from 0.1 to 30 miles. You typed: "
DAY_MESSAGE = "Day must be a day of the week, such as friday or fri. You typed: "
HOUR_MESSAGE = "Hour must be a whole number from 0 to 23, such as 18 for 6 pm. You typed: "
PASSENGERS_MESSAGE = "Passengers must be a whole number from 1 to 6. You typed: "


@pytest.mark.parametrize(
    "option, typed, message",
    [("distance", typed, DISTANCE_MESSAGE)
     for typed in ["45", "0.09", "30.01", "0", "-1", "", "nan", "inf", "three", "3 miles"]]
    + [("day", typed, DAY_MESSAGE)
       for typed in ["fryday", "f", "fr", "frid", "", " ", "5"]]
    + [("hour", typed, HOUR_MESSAGE)
       for typed in ["25", "24", "-1", "18:00", "18.5", "", "nan", "6pm"]]
    + [("passengers", typed, PASSENGERS_MESSAGE)
       for typed in ["0", "7", "-1", "3.5", "2.0", "", "inf", "two"]],
)
def test_wrong_input_gives_the_message(model_file, capsys, option, typed, message):
    exit_code = estimate.main(type_options(**{option: typed}), model_file)

    assert exit_code == 1
    output = capsys.readouterr()
    assert output.err == f"{message}{typed}\n"
    assert output.out == ""


def test_input_is_checked_before_the_model(tmp_path, capsys):
    exit_code = estimate.main(type_options(hour="25"), tmp_path / "no_model.json")

    assert exit_code == 1
    assert capsys.readouterr().err == f"{HOUR_MESSAGE}25\n"


def test_missing_model_gives_the_message(tmp_path, capsys):
    exit_code = estimate.main(type_options(), tmp_path / "no_model.json")

    assert exit_code == 1
    assert capsys.readouterr().err == (
        "There is no trained model yet. Run this first: uv run train.py\n"
    )


def test_damaged_model_gives_the_message(model_file, capsys):
    model_file.write_text("{")

    exit_code = estimate.main(type_options(), model_file)

    assert exit_code == 1
    assert capsys.readouterr().err == (
        "The saved model can't be read. Run this again: uv run train.py\n"
    )


def test_missing_option_gives_the_short_usage_message(model_file, capsys):
    with pytest.raises(SystemExit) as stopped:
        estimate.main(["--distance", "3"], model_file)

    assert stopped.value.code == 2
    assert "the following arguments are required: --day, --hour, --passengers" in (
        capsys.readouterr().err
    )


def test_estimating_does_not_load_the_slow_packages():
    """pandas, pyarrow and matplotlib aren't needed here, and would slow every estimate."""
    project_folder = Path(estimate.__file__).parent
    check = "import sys, estimate; print({'pandas', 'pyarrow', 'matplotlib'} & set(sys.modules))"

    result = subprocess.run(
        [sys.executable, "-c", check], cwd=project_folder, capture_output=True, text=True
    )

    assert result.stdout.strip() == "set()"

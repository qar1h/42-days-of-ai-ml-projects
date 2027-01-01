"""Tests for the train.py command, using a small made-up data file."""

import re

import numpy as np
import pandas as pd
import pytest

import fare_model
import train


def write_city_file(data_file, good_trip_miles):
    """Save good trips that cost $4 plus $3 a mile, and three bad trips.

    One bad trip has no passenger count, and two have a negative fare.
    """
    good_fares = [4.0 + 3.0 * miles for miles in good_trip_miles]
    good_count = len(good_trip_miles)
    trips = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.Timestamp("2026-06-05 18:00"),
            "tpep_dropoff_datetime": pd.Timestamp("2026-06-05 18:15"),
            "passenger_count": [2] * good_count + [None, 1, 1],
            "trip_distance": good_trip_miles + [3.0, 3.0, 3.0],
            "RatecodeID": 1,
            "fare_amount": good_fares + [13.0, -5.0, -5.0],
        }
    )
    trips.to_parquet(data_file)


JUNE_2026_WEEKENDS = [6, 7, 13, 14, 20, 21, 27, 28]
HOUR_EXTRA = {0: 2.0, 6: 1.0, 12: -2.0, 18: -1.0}


def write_varied_city_file(data_file, random_dollars):
    """Save 500 good trips whose fare depends on all five inputs.

    fare = $4 + $3 a mile + $0.50 a passenger + $5 at the weekend + an extra for the hour

    random_dollars adds something the model can't learn, as real fares have.
    """
    random = np.random.default_rng(1)
    miles = random.uniform(1, 20, 500)
    passengers = random.integers(1, 7, 500)
    dates = random.integers(1, 31, 500)
    hours = random.choice(list(HOUR_EXTRA), 500)
    fares = (
        4 + 3 * miles + 0.5 * passengers
        + 5 * np.isin(dates, JUNE_2026_WEEKENDS)
        + np.array([HOUR_EXTRA[hour] for hour in hours])
        + random.normal(0, 1, 500) * random_dollars
    )
    pickup_times = pd.to_datetime(
        [f"2026-06-{date:02} {hour:02}:40" for date, hour in zip(dates, hours)]
    )
    trips = pd.DataFrame(
        {
            "tpep_pickup_datetime": pickup_times,
            "tpep_dropoff_datetime": pickup_times + pd.Timedelta(minutes=15),
            "passenger_count": passengers,
            "trip_distance": miles,
            "RatecodeID": 1,
            "fare_amount": fares,
        }
    )
    trips.to_parquet(data_file)


# With 10 trips, the fixed shuffle keeps aside the second (12 miles, $40) and the
# ninth (10 miles, $34). The other eight cost $17.50 on average.
TEN_TRIPS = [1.0, 12.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 2.0]


def read_miss(output, method):
    """Find the dollars printed for one method."""
    return float(re.search(re.escape(method) + r" +\$([\d.]+)", output).group(1))


def test_training_prints_what_was_dropped_and_the_split(tmp_path, capsys):
    data_file = tmp_path / "trips.parquet"
    write_city_file(data_file, TEN_TRIPS)

    exit_code = train.main(data_file, tmp_path / "fare_model.json", tmp_path)

    assert exit_code == 0
    assert capsys.readouterr().out.startswith("""\
Trips in the file                                13

Dropped, by the first reason that applies:
  No passenger count                              1
  Airport, other special, or unknown rate         0
  Passengers not 1 to 6                           0
  Fare under $3 or over $200                      2
  Distance under 0.1 or over 50 miles             0
  Trip time under 1 or over 180 minutes           0

Trips kept                                       10
  For learning                                    8
  Kept aside for the score                        2
""")


def test_average_fare_guess_comes_from_the_learning_trips(tmp_path, capsys):
    data_file = tmp_path / "trips.parquet"
    write_city_file(data_file, TEN_TRIPS)

    train.main(data_file, tmp_path / "fare_model.json", tmp_path)

    # Guessing $17.50 misses $40 by $22.50 and $34 by $16.50.
    # The average of the kept-aside trips ($37) would have missed by only $3.
    assert read_miss(capsys.readouterr().out, "Always guess the average fare") == 19.50


def test_distance_only_learns_the_price_and_uses_the_learning_scale(tmp_path, capsys):
    data_file = tmp_path / "trips.parquet"
    write_city_file(data_file, TEN_TRIPS)

    train.main(data_file, tmp_path / "fare_model.json", tmp_path)

    # Both kept-aside trips are longer than any learning trip. Scaling them by
    # their own average would make them look ordinary, and the miss would be large.
    assert read_miss(capsys.readouterr().out, "Distance only, our training") < 0.10


def test_all_inputs_learn_what_distance_alone_can_not(tmp_path, capsys):
    data_file = tmp_path / "trips.parquet"
    write_varied_city_file(data_file, random_dollars=0)

    train.main(data_file, tmp_path / "fare_model.json", tmp_path)

    output = capsys.readouterr().out
    assert read_miss(output, "Distance only, our training") > 1
    assert read_miss(output, "All inputs, our training") < 0.10
    assert read_miss(output, "All inputs, NumPy's exact solution") == 0


def test_our_training_is_close_to_the_exact_solution(tmp_path, capsys):
    data_file = tmp_path / "trips.parquet"
    write_varied_city_file(data_file, random_dollars=2)

    train.main(data_file, tmp_path / "fare_model.json", tmp_path)

    output = capsys.readouterr().out
    percent_apart = float(re.search(r"([\d.]+)% apart", output).group(1))
    assert read_miss(output, "All inputs, NumPy's exact solution") > 1
    assert percent_apart < 1


def test_gap_is_worked_out_from_the_exact_solution(capsys):
    train.print_gap(our_miss=2.02, exact_miss=2.00)
    train.print_gap(our_miss=1.98, exact_miss=2.00)

    # $0.02 is 1% of $2.00. It reads the same whichever one is lower.
    assert capsys.readouterr().out.count(" 1.00% apart") == 2


def test_training_with_no_usable_trips_gives_a_message(tmp_path, capsys):
    data_file = tmp_path / "trips.parquet"
    write_city_file(data_file, [])

    exit_code = train.main(data_file, tmp_path / "fare_model.json", tmp_path)

    assert exit_code == 1
    assert capsys.readouterr().err == "There are not enough usable trips to learn from.\n"
    assert not (tmp_path / "fare_model.json").exists()


def test_training_without_data_gives_the_message(tmp_path, capsys):
    exit_code = train.main(tmp_path / "trips.parquet", tmp_path / "fare_model.json", tmp_path)

    assert exit_code == 1
    assert capsys.readouterr().err == (
        "The trip data is not here yet. Run this first: uv run download.py\n"
    )
    assert not (tmp_path / "fare_model.json").exists()


def test_training_saves_a_model_that_has_learned_the_prices(tmp_path):
    data_file = tmp_path / "trips.parquet"
    model_file = tmp_path / "model" / "fare_model.json"
    write_varied_city_file(data_file, random_dollars=0)

    train.main(data_file, model_file, tmp_path)

    model = fare_model.load_model(model_file)
    saturday_trip = fare_model.make_inputs(10, 4, 6, day_of_week=5)
    # $4 + $3 x 10 miles + $0.50 x 4 passengers + $5 at the weekend + $1 at 6:00 = $42
    assert fare_model.predict_fares(model, saturday_trip)[0] == pytest.approx(42, abs=0.10)


def test_saved_average_miss_is_the_printed_one_for_our_training(tmp_path, capsys):
    data_file = tmp_path / "trips.parquet"
    model_file = tmp_path / "fare_model.json"
    write_varied_city_file(data_file, random_dollars=0)

    train.main(data_file, model_file, tmp_path)

    output = capsys.readouterr().out
    saved_miss = f"{fare_model.load_model(model_file).average_miss:.2f}"
    assert saved_miss == f"{read_miss(output, 'All inputs, our training'):.2f}"
    assert saved_miss != f"{read_miss(output, 'All inputs, NumPy\'s exact solution'):.2f}"


def test_training_twice_saves_identical_files(tmp_path):
    data_file = tmp_path / "trips.parquet"
    write_varied_city_file(data_file, random_dollars=2)

    train.main(data_file, tmp_path / "first.json", tmp_path)
    train.main(data_file, tmp_path / "second.json", tmp_path)

    assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()


def test_old_model_is_kept_if_scoring_fails(tmp_path, monkeypatch):
    data_file = tmp_path / "trips.parquet"
    model_file = tmp_path / "fare_model.json"
    write_city_file(data_file, TEN_TRIPS)
    model_file.write_text("the old model")

    def fail(*_):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(train, "score_exact_solution", fail)

    with pytest.raises(RuntimeError):
        train.main(data_file, model_file, tmp_path)
    assert model_file.read_text() == "the old model"

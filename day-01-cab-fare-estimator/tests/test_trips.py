"""Tests for trips.py, using small made-up trips."""

import pandas as pd
import pytest

import trips


def make_trips(*changes):
    """Make one ordinary trip for each set of changes, with those changes applied."""
    ordinary_trip = {
        "pickup_time": pd.Timestamp("2026-06-05 18:00"),
        "dropoff_time": pd.Timestamp("2026-06-05 18:15"),
        "passengers": 2,
        "distance_miles": 3.0,
        "rate_code": 1,
        "fare": 19.3,
    }
    return pd.DataFrame([ordinary_trip | change for change in changes])


WRONG_RATE = "Airport, other special, or unknown rate"
WRONG_PASSENGERS = "Passengers not 1 to 6"
WRONG_FARE = "Fare under $3 or over $200"
WRONG_DISTANCE = "Distance under 0.1 or over 50 miles"
WRONG_TIME = "Trip time under 1 or over 180 minutes"


@pytest.mark.parametrize(
    "bad_trip, reason",
    [
        ({"passengers": None}, "No passenger count"),
        ({"rate_code": 2}, WRONG_RATE),
        ({"rate_code": None}, WRONG_RATE),
        ({"passengers": 0}, WRONG_PASSENGERS),
        ({"passengers": 7}, WRONG_PASSENGERS),
        ({"fare": 2.99}, WRONG_FARE),
        ({"fare": 200.01}, WRONG_FARE),
        ({"fare": -19.3}, WRONG_FARE),
        ({"distance_miles": 0.09}, WRONG_DISTANCE),
        ({"distance_miles": 50.01}, WRONG_DISTANCE),
        ({"dropoff_time": pd.Timestamp("2026-06-05 18:00:59")}, WRONG_TIME),
        ({"dropoff_time": pd.Timestamp("2026-06-05 21:00:01")}, WRONG_TIME),
        ({"dropoff_time": pd.Timestamp("2026-06-05 17:45")}, WRONG_TIME),
    ],
)
def test_bad_trip_is_dropped_and_counted(bad_trip, reason):
    good_trip = {"distance_miles": 4.5}

    kept, dropped = trips.clean_trips(make_trips(bad_trip, good_trip))

    assert list(kept["distance_miles"]) == [4.5]
    assert {why: count for why, count in dropped.items() if count} == {reason: 1}


@pytest.mark.parametrize(
    "trip_on_the_limit",
    [
        {"passengers": 1},
        {"passengers": 6},
        {"fare": 3.0},
        {"fare": 200.0},
        {"distance_miles": 0.1},
        {"distance_miles": 50.0},
        {"dropoff_time": pd.Timestamp("2026-06-05 18:01")},
        {"dropoff_time": pd.Timestamp("2026-06-05 21:00")},
    ],
)
def test_trip_exactly_on_a_limit_is_kept(trip_on_the_limit):
    kept, dropped = trips.clean_trips(make_trips(trip_on_the_limit))

    assert len(kept) == 1
    assert sum(dropped.values()) == 0


def test_trip_is_counted_once_under_the_first_reason():
    no_count_or_rate = {"passengers": None, "rate_code": None}
    wrong_in_every_other_way = {
        "rate_code": 2,
        "passengers": 0,
        "fare": -5.0,
        "distance_miles": 0.0,
        "dropoff_time": pd.Timestamp("2026-06-05 18:00"),
    }
    bad_fare_and_distance = {"fare": 500.0, "distance_miles": 900.0}

    kept, dropped = trips.clean_trips(
        make_trips(no_count_or_rate, wrong_in_every_other_way, bad_fare_and_distance, {})
    )

    assert dropped == {
        "No passenger count": 1,
        WRONG_RATE: 1,
        WRONG_PASSENGERS: 0,
        WRONG_FARE: 1,
        WRONG_DISTANCE: 0,
        WRONG_TIME: 0,
    }
    assert len(kept) == 1


def test_trip_time_is_not_in_the_result():
    """Nobody knows the trip time before the ride, so the model must never see it."""
    kept, _ = trips.clean_trips(make_trips({}, {"passengers": 3}))

    # Without the drop-off time, the trip time can't be worked out again either.
    assert list(kept.columns) == ["pickup_time", "passengers", "distance_miles", "fare"]


def test_split_keeps_every_trip_once():
    ten_trips = make_trips(*[{"fare": float(fare)} for fare in range(10, 20)])

    learning_trips, kept_aside_trips = trips.split_trips(ten_trips)

    assert len(learning_trips) == 8
    assert len(kept_aside_trips) == 2
    all_fares = list(learning_trips["fare"]) + list(kept_aside_trips["fare"])
    assert sorted(all_fares) == list(range(10, 20))
    assert all_fares != list(range(10, 20))  # The trips were shuffled first.


def test_split_is_the_same_every_time():
    hundred_trips = make_trips(*[{"fare": float(fare)} for fare in range(100)])

    first_learning, first_kept_aside = trips.split_trips(hundred_trips)
    second_learning, second_kept_aside = trips.split_trips(hundred_trips)

    pd.testing.assert_frame_equal(first_learning, second_learning)
    pd.testing.assert_frame_equal(first_kept_aside, second_kept_aside)


CITY_COLUMNS = {
    "pickup_time": "tpep_pickup_datetime",
    "dropoff_time": "tpep_dropoff_datetime",
    "passengers": "passenger_count",
    "distance_miles": "trip_distance",
    "rate_code": "RatecodeID",
    "fare": "fare_amount",
}


def test_reading_gives_only_the_six_columns_with_clear_names(tmp_path):
    city_file = tmp_path / "trips.parquet"
    expected = make_trips({}, {"fare": 50.0})
    expected.rename(columns=CITY_COLUMNS).assign(tip_amount=4.0).to_parquet(city_file)

    pd.testing.assert_frame_equal(trips.read_trips(city_file), expected)


def test_missing_data_file_gives_the_message(tmp_path):
    with pytest.raises(trips.TripDataError) as problem:
        trips.read_trips(tmp_path / "trips.parquet")

    assert str(problem.value) == (
        "The trip data is not here yet. Run this first: uv run download.py"
    )


def test_unreadable_data_file_gives_the_message(tmp_path):
    not_parquet = tmp_path / "trips.parquet"
    not_parquet.write_text("this is not a table")

    with pytest.raises(trips.TripDataError) as problem:
        trips.read_trips(not_parquet)

    assert str(problem.value) == (
        "The trip data can't be read. Delete the data folder, then run: uv run download.py"
    )


@pytest.mark.parametrize(
    "column, wrong_values",
    [
        ("pickup_time", ["2026-06-05 18:00", "2026-06-05 19:00"]),
        ("dropoff_time", [1, 2]),
        ("pickup_time", pd.to_datetime(["2026-06-05 18:00"] * 2).tz_localize("UTC")),
        ("passengers", ["2", "3"]),
        ("passengers", [True, False]),
        ("distance_miles", ["3.0", "far"]),
        ("rate_code", pd.to_datetime(["2026-06-05"] * 2)),
        ("fare", ["19.3", "20.1"]),
    ],
)
def test_wrong_kind_of_values_gives_the_message(tmp_path, column, wrong_values):
    """The six names are right, but one column doesn't hold what it should."""
    city_file = tmp_path / "trips.parquet"
    wrong_trips = make_trips({}, {}).assign(**{column: wrong_values})
    wrong_trips.rename(columns=CITY_COLUMNS).to_parquet(city_file)

    with pytest.raises(trips.TripDataError) as problem:
        trips.read_trips(city_file)

    assert str(problem.value) == (
        "The trip data can't be read. Delete the data folder, then run: uv run download.py"
    )


@pytest.mark.parametrize("whole_numbers", [True, False])
def test_city_may_store_counts_with_or_without_decimals(tmp_path, whole_numbers):
    """A missing count turns the whole column into decimals, and both are fine."""
    city_file = tmp_path / "trips.parquet"
    second_count = 3 if whole_numbers else None
    some_trips = make_trips({}, {"passengers": second_count, "rate_code": second_count})
    some_trips.rename(columns=CITY_COLUMNS).to_parquet(city_file)

    assert len(trips.read_trips(city_file)) == 2

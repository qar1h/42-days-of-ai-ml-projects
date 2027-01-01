"""Tests for the charts, using made-up data. How they look is checked by eye."""

import matplotlib.image
import numpy as np
import pandas as pd
import pytest

import charts
import train

CHART_NAMES = ["learning_rates.png", "predicted_vs_real.png", "training_error.png"]


def make_trips(count):
    """Trips at different times and distances, costing $4 plus $3 a mile."""
    random = np.random.default_rng(1)
    miles = random.uniform(1, 20, count)
    return pd.DataFrame(
        {
            "pickup_time": pd.date_range("2026-06-01", periods=count, freq="5h"),
            "passengers": random.integers(1, 7, count),
            "distance_miles": miles,
            "fare": 4 + 3 * miles,
        }
    )


def draw_all(charts_folder):
    charts.draw_training_error([400.0, 90.0, 30.0, 20.0], charts_folder)
    charts.draw_learning_rates(
        {rate: [400.0, 300.0, 200.0] for rate in charts.RATES_TO_COMPARE}, charts_folder
    )
    charts.draw_predicted_vs_real(
        np.array([10.0, 20.0, 60.0]), np.array([12.0, 19.0, 70.0]), 515050, charts_folder
    )


def test_training_creates_all_three_charts(tmp_path):
    data_file = tmp_path / "trips.parquet"
    trips = make_trips(50)
    pd.DataFrame(
        {
            "tpep_pickup_datetime": trips["pickup_time"],
            "tpep_dropoff_datetime": trips["pickup_time"] + pd.Timedelta(minutes=15),
            "passenger_count": trips["passengers"],
            "trip_distance": trips["distance_miles"],
            "RatecodeID": 1,
            "fare_amount": trips["fare"],
        }
    ).to_parquet(data_file)

    exit_code = train.main(data_file, tmp_path / "fare_model.json", tmp_path / "charts")

    assert exit_code == 0
    assert sorted(path.name for path in (tmp_path / "charts").iterdir()) == CHART_NAMES


@pytest.mark.parametrize("chart_name", CHART_NAMES)
def test_chart_has_a_solid_white_background(tmp_path, chart_name):
    """A see-through background would hide the dark text on GitHub's dark theme."""
    draw_all(tmp_path)

    picture = matplotlib.image.imread(tmp_path / chart_name)

    assert picture[0, 0].tolist() == [1, 1, 1, 1]  # Red, green, blue and solidness.


def test_drawing_twice_gives_identical_files(tmp_path):
    draw_all(tmp_path / "first")
    draw_all(tmp_path / "second")

    for name in CHART_NAMES:
        first, second = tmp_path / "first" / name, tmp_path / "second" / name
        assert first.read_bytes() == second.read_bytes()


def test_learning_rates_are_compared_over_exactly_25_steps():
    losses_by_rate = train.compare_learning_rates(make_trips(200))

    assert list(losses_by_rate) == [0.01, 0.1, 0.3, 0.9]
    # The loss before training, then one for each step.
    assert [len(losses) for losses in losses_by_rate.values()] == [26, 26, 26, 26]
    # A small rate is still far behind the one we use.
    assert losses_by_rate[0.01][-1] > 10 * losses_by_rate[0.1][-1]

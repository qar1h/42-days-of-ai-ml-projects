"""Tests for fare_model.py."""

import json

import numpy as np
import pytest

import fare_model


def test_scaling_subtracts_the_average_and_divides_by_the_spread():
    inputs = np.array([[1.0, 10.0], [3.0, 50.0]])

    averages, spreads = fare_model.measure_scale(inputs)
    scaled = fare_model.scale_inputs(inputs, averages, spreads)

    assert list(averages) == [2, 30]
    assert list(spreads) == [1, 20]
    # The first column is all ones, for the starting amount.
    assert scaled.tolist() == [[1, -1, -1], [1, 1, 1]]


def test_new_trips_are_scaled_with_the_learning_trips_numbers():
    learning_inputs = np.array([[1.0], [3.0]])
    averages, spreads = fare_model.measure_scale(learning_inputs)

    scaled = fare_model.scale_inputs(np.array([[10.0]]), averages, spreads)

    assert scaled.tolist() == [[1, 8]]


@pytest.mark.parametrize("same_value", [3.0, 0.1])
def test_input_that_never_changes_gets_a_spread_of_1(same_value):
    # Rounding gives 1,000 copies of 0.1 a tiny spread that is not exactly 0.
    inputs = np.full((1000, 1), same_value)

    _, spreads = fare_model.measure_scale(inputs)

    assert list(spreads) == [1]


FRIDAY, SATURDAY, SUNDAY, MONDAY = 4, 5, 6, 0


def test_trip_becomes_five_inputs():
    inputs = fare_model.make_inputs(distance_miles=3, passengers=2, hour=18, day_of_week=FRIDAY)

    # Miles, passengers, clock position (-1, 0) for 18:00, and not a weekend.
    assert inputs.shape == (1, 5)
    assert inputs[0] == pytest.approx([3, 2, -1, 0, 0])


def test_23_and_0_are_neighbours_on_the_clock():
    def clock_position(hour):
        return fare_model.make_inputs(3, 2, hour, FRIDAY)[0, 2:4]

    def gap(one_hour, other_hour):
        return np.linalg.norm(clock_position(one_hour) - clock_position(other_hour))

    assert gap(23, 0) == pytest.approx(gap(0, 1))
    assert gap(23, 0) < gap(22, 0) < gap(12, 0)


@pytest.mark.parametrize(
    "day, switch", [(FRIDAY, 0), (SATURDAY, 1), (SUNDAY, 1), (MONDAY, 0)]
)
def test_weekend_switch(day, switch):
    assert fare_model.make_inputs(3, 2, 18, day)[0, 4] == switch


def test_many_trips_give_the_same_inputs_as_one_at_a_time():
    miles = np.array([3.0, 0.5, 12.0])
    passengers = np.array([2, 1, 6])
    hours = np.array([18, 0, 7])
    days = np.array([FRIDAY, SATURDAY, SUNDAY])

    together = fare_model.make_inputs(miles, passengers, hours, days)

    one_at_a_time = [
        fare_model.make_inputs(3.0, 2, 18, FRIDAY)[0],
        fare_model.make_inputs(0.5, 1, 0, SATURDAY)[0],
        fare_model.make_inputs(12.0, 6, 7, SUNDAY)[0],
    ]
    assert together.tolist() == np.array(one_at_a_time).tolist()


def make_model():
    """A model whose numbers don't round neatly, as in real life."""
    return fare_model.FareModel(
        averages=np.array([2.1, 1.3, 0.1, -0.2, 0.3]),
        spreads=np.array([1.7, 0.9, 0.7, 0.6, 1 / 3]),
        weights=np.array([17.06028250060, 11.89269654963, 0.1, -0.7, -1.1, -0.4]),
        average_miss=2.8426081234567,
    )


def test_saved_and_loaded_model_gives_exactly_the_same_fare(tmp_path):
    model_file = tmp_path / "model" / "fare_model.json"
    model = make_model()
    trip = fare_model.make_inputs(3, 2, 18, FRIDAY)

    fare_model.save_model(model, "trips.parquet", model_file)
    loaded = fare_model.load_model(model_file)

    assert fare_model.predict_fares(loaded, trip) == fare_model.predict_fares(model, trip)
    assert loaded.average_miss == model.average_miss


def test_saved_model_can_be_read_by_a_person(tmp_path):
    model_file = tmp_path / "fare_model.json"

    fare_model.save_model(make_model(), "trips.parquet", model_file)

    assert json.loads(model_file.read_text()) == {
        "predicts": "meter fare in dollars, standard city rate",
        "trained_on": "trips.parquet",
        "average_miss": 2.8426081234567,
        "starting_amount": 17.06028250060,
        "inputs": [
            {
                "name": "distance_miles",
                "average": 2.1,
                "spread": 1.7,
                "weight": 11.89269654963,
            },
            {"name": "passengers", "average": 1.3, "spread": 0.9, "weight": 0.1},
            {"name": "hour_sine", "average": 0.1, "spread": 0.7, "weight": -0.7},
            {"name": "hour_cosine", "average": -0.2, "spread": 0.6, "weight": -1.1},
            {"name": "weekend", "average": 0.3, "spread": 1 / 3, "weight": -0.4},
        ],
    }


def test_saved_model_has_no_windows_line_endings(tmp_path):
    model_file = tmp_path / "fare_model.json"

    fare_model.save_model(make_model(), "trips.parquet", model_file)

    assert b"\n" in model_file.read_bytes()
    assert b"\r" not in model_file.read_bytes()


def test_missing_model_gives_the_message(tmp_path):
    with pytest.raises(fare_model.ModelError) as problem:
        fare_model.load_model(tmp_path / "fare_model.json")

    assert str(problem.value) == (
        "There is no trained model yet. Run this first: uv run train.py"
    )


def remove_field(name):
    return lambda contents: contents.pop(name)


def change_first_input(name, value):
    return lambda contents: contents["inputs"][0].update({name: value})


@pytest.mark.parametrize(
    "damage",
    [
        remove_field("predicts"),
        remove_field("trained_on"),
        remove_field("average_miss"),
        remove_field("starting_amount"),
        remove_field("inputs"),
        lambda contents: contents.update(predicts="tips in dollars"),
        lambda contents: contents.update(average_miss="2.84"),
        lambda contents: contents.update(average_miss=-2.84),
        lambda contents: contents.update(starting_amount=None),
        lambda contents: contents.update(starting_amount=True),
        lambda contents: contents.update(starting_amount=float("nan")),
        lambda contents: contents.update(starting_amount=10**400),
        lambda contents: contents.update(inputs=[1, 2, 3, 4, 5]),
        lambda contents: contents["inputs"].reverse(),
        lambda contents: contents["inputs"].pop(),
        lambda contents: contents["inputs"][0].pop("weight"),
        change_first_input("weight", "11.9"),
        change_first_input("average", [2.1]),
        change_first_input("spread", float("inf")),
        change_first_input("spread", 0),
        change_first_input("spread", -1.7),
    ],
)
def test_model_that_is_wrong_inside_gives_the_message(tmp_path, damage):
    model_file = tmp_path / "fare_model.json"
    fare_model.save_model(make_model(), "trips.parquet", model_file)
    contents = json.loads(model_file.read_text())
    damage(contents)

    assert_can_not_be_read(model_file, json.dumps(contents).encode())


@pytest.mark.parametrize("contents", [b"", b"{", b"[]", b"null", b"3", b"\xff\xfe\x00"])
def test_file_that_is_not_a_model_gives_the_message(tmp_path, contents):
    assert_can_not_be_read(tmp_path / "fare_model.json", contents)


def assert_can_not_be_read(model_file, contents):
    model_file.write_bytes(contents)
    with pytest.raises(fare_model.ModelError) as problem:
        fare_model.load_model(model_file)
    assert str(problem.value) == (
        "The saved model can't be read. Run this again: uv run train.py"
    )

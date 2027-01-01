"""Clean the taxi trips and split them for learning and scoring."""

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas.api.types import is_bool_dtype, is_datetime64_dtype, is_numeric_dtype

# The six columns we need, with the city's names and our clearer ones.
COLUMN_NAMES = {
    "tpep_pickup_datetime": "pickup_time",
    "tpep_dropoff_datetime": "dropoff_time",
    "passenger_count": "passengers",
    "trip_distance": "distance_miles",
    "RatecodeID": "rate_code",
    "fare_amount": "fare",
}
TIME_COLUMNS = ["pickup_time", "dropoff_time"]

# The facts the model may learn from. The trip time is left out on purpose: nobody
# knows it before the ride.
KNOWN_BEFORE_RIDE = ["pickup_time", "passengers", "distance_miles"]

LEARNING_SHARE = 0.8
SHUFFLE_SEED = 42

UNREADABLE_MESSAGE = (
    "The trip data can't be read. Delete the data folder, then run: uv run download.py"
)


class TripDataError(Exception):
    """The trip data can't be used. The text tells the user what to do."""


def read_trips(data_file):
    """Read the columns we need from the city's Parquet file."""
    try:
        trips = pd.read_parquet(data_file, columns=list(COLUMN_NAMES))
    except FileNotFoundError:
        raise TripDataError("The trip data is not here yet. Run this first: uv run download.py")
    except (OSError, pa.ArrowException):
        raise TripDataError(UNREADABLE_MESSAGE)
    trips = trips.rename(columns=COLUMN_NAMES)
    if not has_right_kinds(trips):
        raise TripDataError(UNREADABLE_MESSAGE)
    return trips


def has_right_kinds(trips):
    """Say whether the time columns hold times and all the others hold numbers."""
    for name, column in trips.items():
        if name in TIME_COLUMNS:
            is_right = is_datetime64_dtype(column)
        else:
            # pandas counts True and False as numbers, but they make no sense here.
            is_right = is_numeric_dtype(column) and not is_bool_dtype(column)
        if not is_right:
            return False
    return True


def check_trips(trips):
    """Return each reason for dropping a trip, with a mask of the trips that pass.

    A mask is a column holding True or False for each trip. A missing value never
    passes. `between` allows the limits themselves.
    """
    trip_time = trips["dropoff_time"] - trips["pickup_time"]
    minutes = trip_time.dt.total_seconds() / 60
    return {
        "No passenger count": trips["passengers"].notna(),
        "Airport, other special, or unknown rate": trips["rate_code"] == 1,
        "Passengers not 1 to 6": trips["passengers"].between(1, 6),
        "Fare under $3 or over $200": trips["fare"].between(3, 200),
        "Distance under 0.1 or over 50 miles": trips["distance_miles"].between(0.1, 50),
        "Trip time under 1 or over 180 minutes": minutes.between(1, 180),
    }


def clean_trips(trips):
    """Return the trips worth learning from, and how many were dropped for each reason.

    A trip that fails several checks is counted only once, under the first one.
    """
    still_good = pd.Series(True, index=trips.index)
    dropped = {}
    for reason, passes in check_trips(trips).items():
        dropped[reason] = int((still_good & ~passes).sum())
        still_good = still_good & passes
    return trips.loc[still_good, KNOWN_BEFORE_RIDE + ["fare"]], dropped


def split_trips(trips):
    """Shuffle the trips, then split them into learning trips and kept-aside trips."""
    # A fixed seed makes the "random" order the same on every run.
    shuffled_rows = np.random.default_rng(SHUFFLE_SEED).permutation(len(trips))
    learning_count = int(len(trips) * LEARNING_SHARE)
    learning_trips = trips.iloc[shuffled_rows[:learning_count]]
    kept_aside_trips = trips.iloc[shuffled_rows[learning_count:]]
    return learning_trips, kept_aside_trips

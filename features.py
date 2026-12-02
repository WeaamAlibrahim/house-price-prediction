"""Feature definitions shared by training and prediction.

Keeping this logic in one place guarantees that the model sees exactly the
same features at prediction time as it did during training.
"""

import numpy as np
import pandas as pd

TARGET = "MedHouseVal"  # median house value, in units of $100,000

RAW_FEATURES = [
    "MedInc",      # median income in the block group (in $10,000s)
    "HouseAge",    # median house age
    "AveRooms",    # average rooms per household
    "AveBedrms",   # average bedrooms per household
    "Population",  # block group population
    "AveOccup",    # average household members
    "Latitude",
    "Longitude",
]

ENGINEERED_FEATURES = [
    "BedroomRatio",   # share of rooms that are bedrooms
    "RoomsPerPerson", # living space per person
    "DistToLA",       # distance (in degrees) to Los Angeles
    "DistToSF",       # distance (in degrees) to San Francisco
]

FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

# (latitude, longitude) of the two biggest price drivers on the California coast
_LA = (34.05, -118.25)
_SF = (37.77, -122.42)


def _distance(lat, lon, point):
    return np.sqrt((lat - point[0]) ** 2 + (lon - point[1]) ** 2)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with the raw columns plus engineered features."""
    out = df[RAW_FEATURES].copy()
    out["BedroomRatio"] = out["AveBedrms"] / out["AveRooms"]
    out["RoomsPerPerson"] = out["AveRooms"] / out["AveOccup"]
    out["DistToLA"] = _distance(out["Latitude"], out["Longitude"], _LA)
    out["DistToSF"] = _distance(out["Latitude"], out["Longitude"], _SF)
    return out[FEATURES]

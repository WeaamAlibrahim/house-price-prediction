"""Predict the median house value of a California block group with the trained model.

Run train.py first, then for example:
    python predict.py
    python predict.py --med-inc 5.2 --house-age 20 --latitude 34.05 --longitude -118.25
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from features import RAW_FEATURES, add_features

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.joblib"
DOLLARS_PER_UNIT = 100_000

# Defaults: an example block group near San Francisco / Berkeley
DEFAULTS = {
    "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.98, "AveBedrms": 1.02,
    "Population": 322.0, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23,
}

HELP = {
    "MedInc": "median income of the area, in $10,000s (8.3 = $83,000)",
    "HouseAge": "median age of the houses in years",
    "AveRooms": "average number of rooms per household",
    "AveBedrms": "average number of bedrooms per household",
    "Population": "number of people living in the area",
    "AveOccup": "average number of people per household",
    "Latitude": "latitude (California: about 32.5 to 42)",
    "Longitude": "longitude (California: about -124.5 to -114)",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for feature in RAW_FEATURES:
        flag = "--" + "".join("-" + c.lower() if c.isupper() else c for c in feature).lstrip("-")
        parser.add_argument(flag, dest=feature, type=float, default=DEFAULTS[feature],
                            help=f"{HELP[feature]} (default: {DEFAULTS[feature]})")
    args = vars(parser.parse_args())

    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run `python train.py` first.")

    bundle = joblib.load(MODEL_PATH)
    X = add_features(pd.DataFrame([args]))
    price = float(bundle["model"].predict(X)[0]) * DOLLARS_PER_UNIT

    print(f"Model: {bundle['name']}")
    for feature in RAW_FEATURES:
        print(f"  {feature:<11} {args[feature]}")
    print(f"Predicted median house value: ${price:,.0f}")


if __name__ == "__main__":
    main()

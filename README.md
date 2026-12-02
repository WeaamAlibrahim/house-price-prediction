# California House Price Prediction

An end-to-end machine learning project that predicts the median house value of a California neighborhood from census data. It covers the full workflow: data cleaning, exploratory analysis, feature engineering, model comparison with cross-validation, hyperparameter tuning, honest evaluation on a held-out test set, and feature importance analysis.

## Highlights

- Cleaned the data and removed unrealistic records (e.g. neighborhoods with 1,000+ people per household).
- Engineered 4 new features, including the distance to Los Angeles and San Francisco.
- Compared 4 models with 5-fold cross-validation: Linear Regression, Ridge, Random Forest and Gradient Boosting.
- Tuned the Gradient Boosting model with randomized search.
- Selected the final model using cross-validation only, so the test set stays untouched until the final report.
- Explained the model with permutation feature importance.
- Includes a command-line tool to predict the price for any new neighborhood.

## Results

Evaluated on a held-out test set of 4,099 neighborhoods (20% of the cleaned data):

| Model | CV RMSE ($) | Test RMSE ($) | Test MAE ($) | Test R² |
|---|---|---|---|---|
| **Gradient Boosting (tuned)** | **44,815** | **43,540** | **28,588** | **0.857** |
| Gradient Boosting | 46,065 | 44,658 | 30,038 | 0.849 |
| Random Forest | 49,101 | 47,871 | 30,791 | 0.827 |
| Ridge Regression | 65,004 | 65,576 | 47,296 | 0.675 |
| Linear Regression | 65,003 | 65,580 | 47,293 | 0.675 |

![Model comparison](results/02_model_comparison.png)
![Actual vs predicted](results/03_predictions.png)
![Feature importance](results/04_feature_importance.png)

**Key findings:**

- The tuned Gradient Boosting model cut the test error by about 34% compared with linear regression (RMSE $43.5K vs $65.6K) and explains about 86% of the variance in house prices (R² = 0.857). Its average error (MAE) is about $28.6K.
- Tree-based models clearly beat the linear models, which suggests the relationship between location, income and price is strongly non-linear.
- Hyperparameter tuning gave a further improvement of about 2.5% in test RMSE over default Gradient Boosting.
- Cross-validation error ($44.8K) and test error ($43.5K) are close, so the model is not overfitting.
- According to permutation importance, **location (latitude and longitude)** and **median income** are the strongest price drivers.

## Dataset

The [California Housing dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) (from the 1990 US census, ~20,000 neighborhoods). It is downloaded automatically by scikit-learn the first time you run the code, so you do not need to download anything manually.

| Feature | Meaning |
|---|---|
| MedInc | Median income in the area ($10,000s) |
| HouseAge | Median age of houses |
| AveRooms / AveBedrms | Average rooms / bedrooms per household |
| Population | People living in the area |
| AveOccup | Average people per household |
| Latitude / Longitude | Location |
| **MedHouseVal** (target) | Median house value ($100,000s) |

## Project structure

```
house-price-prediction/
├── train.py            # cleaning, training, comparison, evaluation, plots
├── predict.py          # predict the price for a new neighborhood
├── features.py         # feature engineering shared by both scripts
├── requirements.txt    # dependencies
├── results/            # generated charts, metrics and comparison table
└── models/             # generated trained model (not tracked by git)
```

## How to run

You need Python 3.9 or newer.

```bash
# 1. Get the code
git clone https://github.com/<your-username>/house-price-prediction.git
cd house-price-prediction

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train and evaluate the models (about 1-3 minutes)
python train.py

# 5. Predict the price of a neighborhood
python predict.py --med-inc 5.2 --house-age 20 --latitude 34.05 --longitude -118.25
```

Use `python train.py --quick` for a faster run with less tuning, and `python predict.py --help` to see all inputs.

## Approach

1. **Cleaning:** dropped duplicates and rows with impossible averages (rooms > 15, bedrooms > 5, occupancy > 10).
2. **Feature engineering:** `BedroomRatio`, `RoomsPerPerson`, `DistToLA`, `DistToSF`.
3. **Split:** 80% train / 20% test with a fixed random seed for reproducibility.
4. **Model selection:** 5-fold cross-validation on the training set only.
5. **Tuning:** randomized search over learning rate, number of iterations, tree size, leaf size and regularization.
6. **Evaluation:** RMSE, MAE and R² on the held-out test set.
7. **Interpretation:** permutation importance on the test set (how much the error grows when a feature is shuffled).

## Limitations and ideas for improvement

- The prices in this dataset are **capped at $500,000**, so the model cannot learn about more expensive areas.
- The data is from **1990** and describes whole neighborhoods, not individual houses, so predictions are not suitable for real-world valuation.
- Possible next steps: add XGBoost/LightGBM, use SHAP for per-prediction explanations, try a neural network, and wrap the model in a small web app (Streamlit or Gradio).

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, joblib

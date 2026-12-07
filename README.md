# Implementation of Random Forest Algorithm for Weather Prediction
## AIM:
To write a program to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm.

## Problem Statement and Dataset



## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries and load the weather station dataset, then check the columns and null values.
2. Extract date features (month, day, hour, day of week) and select the input features: humidity, atmospheric pressure, wind speed and date information.
3. Select the targets (temperature, PM2.5 and energy), clean the data and split it into training and testing sets.
4. Train a `RandomForestRegressor` for each target, evaluate it using R² score, MAE and RMSE, perform 5-fold cross-validation, and interpret the results.

## Program:

```python
"""
Program to implement the Random Forest Algorithm to predict daily temperature, PM2.5 pollution level and Energy based on environmental sensor data.
Developed by: THARUN G
RegisterNumber: 212224250019
"""

import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load the dataset
file = glob.glob("weather-station*.csv")[0]
data = pd.read_csv(file)
print(list(data.columns))
print(data.head())
data.info()
print(data.isnull().sum())

# Helper to find a column by keyword
def find_col(keywords):
    for c in data.columns:
        name = c.lower().replace(" ", "").replace("_", "")
        if any(k in name for k in keywords):
            return c
    return None

# Date information -> features
date_col = find_col(["date", "time"])
date_feats = []
if date_col:
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data["month"] = data[date_col].dt.month
    data["day"] = data[date_col].dt.day
    data["hour"] = data[date_col].dt.hour
    data["dayofweek"] = data[date_col].dt.dayofweek
    date_feats = ["month", "day", "hour", "dayofweek"]

# Input features
features = [c for c in [find_col(["humid"]), find_col(["press"]), find_col(["wind"])] if c]
features += date_feats

# Targets
targets = {
    "Temperature": find_col(["temp"]),
    "PM2.5": find_col(["pm2.5", "pm25"]),
    "Energy": find_col(["energy", "kwh", "power"]),
}
targets = {k: v for k, v in targets.items() if v}
print("Features used:", features)
print("Targets used:", targets)

# Clean the data
cols = list(set(features + list(targets.values())))
df = data[cols].apply(pd.to_numeric, errors="coerce").dropna()

# Train, evaluate and cross-validate one Random Forest per target
results = []
fig1, axes1 = plt.subplots(1, len(targets), figsize=(6 * len(targets), 5))
fig2, axes2 = plt.subplots(1, len(targets), figsize=(6 * len(targets), 5))
axes1, axes2 = np.atleast_1d(axes1), np.atleast_1d(axes2)

for i, (name, col) in enumerate(targets.items()):
    x = df[features]
    y = df[col]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(x_train, y_train)
    y_pred = rf.predict(x_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    cv = cross_val_score(RandomForestRegressor(n_estimators=100, random_state=42),
                         x, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")

    results.append([name, r2, mae, rmse, cv.mean(), cv.std()])

    axes1[i].scatter(y_test, y_pred, alpha=0.5)
    axes1[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    axes1[i].set_title(f"{name}: Actual vs Predicted")
    axes1[i].set_xlabel("Actual")
    axes1[i].set_ylabel("Predicted")

    axes2[i].barh(features, rf.feature_importances_)
    axes2[i].set_title(f"{name}: Feature Importance")

fig1.tight_layout()
fig2.tight_layout()

# Results table
res = pd.DataFrame(results, columns=["Target", "R2", "MAE", "RMSE", "CV R2 mean", "CV R2 std"])
print(res.round(4))
plt.show()

# Interpretation
for _, r in res.iterrows():
    print(f"{r['Target']}: R2 = {r['R2']:.3f}, CV R2 = {r['CV R2 mean']:.3f} "
          f"(+/- {r['CV R2 std']:.3f}), MAE = {r['MAE']:.3f}, RMSE = {r['RMSE']:.3f}")
```

## Output:
<img width="1287" height="551" alt="image" src="https://github.com/user-attachments/assets/cb0b047b-93f2-41bf-a21b-01f0418e1dfa" />

## Result:
Thus the program to implement the Random Forest Algorithm to predict daily temperature, PM2.5 pollution level and Energy based on environmental sensor data is written and verified using python programming.

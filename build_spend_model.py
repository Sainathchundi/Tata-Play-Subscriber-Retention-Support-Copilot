import pandas as pd
import numpy as np
from itertools import combinations
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
subscribers = pd.read_csv("data/clean/subscribers.csv")
print("Total subscribers:", len(subscribers))

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[correlation_features].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

print("\nPAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9")

for feature1, feature2 in combinations(correlation_features, 2):
    correlation = correlation_matrix.loc[feature1, feature2]

    if abs(correlation) > 0.9:
        print(feature1, "<->", feature2, ":", round(correlation, 3))

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

data = subscribers[subscribers["churned"] == 0].copy()

data = data.dropna(subset=[target])

print("\nMISSING FEATURE VALUES")
print(data[features].isnull().sum())

if data[features].isnull().sum().sum() > 0:
    raise ValueError("Input features contain missing values. Check before modelling.")

X = data[features]
y = data[target]

print("\nNon-churned modelling rows:", len(data))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING ROWS:", len(X_train))
print("TEST ROWS:", len(X_test))

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

linear_pipeline.fit(X_train, y_train)

linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

print("\nLINEAR REGRESSION")
print("Mean CV R2:", round(linear_cv_scores.mean(), 4))

alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_search = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_search.fit(X_train, y_train)

best_ridge = ridge_search.best_estimator_
Path("outputs").mkdir(exist_ok=True)

joblib.dump(
    best_ridge,
    "outputs/best_ridge_spend_model.joblib"
)

print("Ridge spend model saved successfully.")
print("\nRIDGE")
print("Best alpha:", ridge_search.best_params_["model__alpha"])
print("Best CV R2:", round(ridge_search.best_score_, 4))

lasso_search = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_search.fit(X_train, y_train)

best_lasso = lasso_search.best_estimator_

print("\nLASSO")
print("Best alpha:", lasso_search.best_params_["model__alpha"])
print("Best CV R2:", round(lasso_search.best_score_, 4))

models = {
    "Linear Regression": linear_pipeline,
    "Ridge": best_ridge,
    "Lasso": best_lasso
}

print("\nTEST SET RESULTS")

for name, model in models.items():

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("\n", name)
    print("Test R2:", round(r2, 4))
    print("Test MAE:", round(mae, 2))
    print("Test RMSE:", round(rmse, 2))
lasso_coefficients = best_lasso.named_steps["model"].coef_

lasso_table = pd.DataFrame({
    "feature": features,
    "coefficient": lasso_coefficients
})

print("\nLASSO COEFFICIENTS")
print(lasso_table.to_string(index=False))

zero_features = lasso_table.loc[
    lasso_table["coefficient"] == 0,
    "feature"
].tolist()

print("\nFEATURES REMOVED BY LASSO:")
print(zero_features)

linear_coefficients = []
ridge_coefficients = []

for k in range(5):

    X_sample = X_train.sample(frac=0.8, random_state=k)

    y_sample = y_train.loc[X_sample.index]

    linear_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_model.fit(X_sample, y_sample)

    linear_coefficient = linear_model.named_steps["model"].coef_[
        features.index("hours_watched_per_week")
    ]

    linear_coefficients.append(linear_coefficient)

    ridge_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_model.fit(X_sample, y_sample)

    ridge_coefficient = ridge_model.named_steps["model"].coef_[
        features.index("hours_watched_per_week")
    ]

    ridge_coefficients.append(ridge_coefficient)

linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nSTABILITY EXPERIMENT")
print("Linear Regression coefficients:", linear_coefficients)
print("Ridge coefficients:", ridge_coefficients)

print("\nPopulation standard deviation (ddof=0)")
print("Linear Regression:", round(linear_std, 4))
print("Ridge:", round(ridge_std, 4))

print("\nStability comparison:")
if ridge_std < linear_std:
    print("Ridge coefficients are more stable.")
else:
    print("Check the results: Ridge was not more stable in this run.")

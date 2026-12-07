
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score,recall_score, confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from pathlib import Path
import joblib
from features import build_model_features
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
print("Subscriber rows:", len(subscribers))
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Duplicate subscriber IDs:", subscribers["subscriber_id"].duplicated().sum())
model_data = build_model_features(
    subscribers,
    recharges
)

print("Modelling table shape:", model_data.shape)

print(
    "Missing recency_days:",
    model_data["recency_days"].isna().sum()
)

print(model_data.head())

model_data.to_csv(
    "data/modeling_table.csv",
    index=False
)

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]
X = model_data[numeric_features + categorical_features]

y = model_data["churned"]


X_remaining, X_test, y_remaining, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)
print("Training rows:", len(X_train))
print("Training churners:", y_train.sum())

print("Validation rows:", len(X_val))
print("Validation churners:", y_val.sum())

print("Test rows:", len(X_test))
print("Test churners:", y_test.sum())

def create_pipeline(numeric_cols, categorical_cols):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    return model
leaky_numeric = numeric_features + [
    "next_cycle_recharge_inr"
]

leaky_categorical = categorical_features + [
    "closure_request_logged"
]

leaky_features = leaky_numeric + leaky_categorical

X_leaky = model_data[leaky_features]

X_train_leaky = X_leaky.loc[X_train.index]
X_val_leaky = X_leaky.loc[X_val.index]

leaky_model = create_pipeline(
    leaky_numeric,
    leaky_categorical
)

leaky_model.fit(X_train_leaky, y_train)

leaky_predictions = leaky_model.predict(X_val_leaky)

leaky_accuracy = accuracy_score(
    y_val, leaky_predictions
)

leaky_f1 = f1_score(
    y_val, leaky_predictions
)

print("WITH LEAKAGE")
print("Accuracy:", round(leaky_accuracy, 3))
print("Churn F1:", round(leaky_f1, 3))


clean_model = create_pipeline(
    numeric_features,
    categorical_features
)

clean_model.fit(X_train, y_train)

clean_predictions = clean_model.predict(X_val)

clean_accuracy = accuracy_score(
    y_val, clean_predictions
)
clean_f1 = f1_score(
    y_val, clean_predictions
)
print("WITHOUT LEAKAGE")
print("Accuracy:", round(clean_accuracy, 3))
print("Churn F1:", round(clean_f1, 3))
comparison = pd.DataFrame({
    "Experiment": [
        "With leakage",
        "Without leakage"
    ],
    "Accuracy": [
        leaky_accuracy,
        clean_accuracy
    ],
    "Churn F1": [
        leaky_f1,
        clean_f1
    ]
})
print(comparison.round(3))

os.makedirs("data/splits", exist_ok=True)

pd.DataFrame({"subscriber_id": model_data.loc[X_train.index, "subscriber_id"]}).to_csv(
    "data/splits/train_ids.csv", index=False
)

pd.DataFrame({"subscriber_id": model_data.loc[X_val.index, "subscriber_id"]}).to_csv(
    "data/splits/validation_ids.csv", index=False
)

pd.DataFrame({"subscriber_id": model_data.loc[X_test.index, "subscriber_id"]}).to_csv(
    "data/splits/test_ids.csv", index=False
)

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


X_train_transformed = preprocessor.fit_transform(X_train)

X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)

print("Output columns:", X_train_transformed.shape[1])


learned_median_age = (
    preprocessor
    .named_transformers_["numeric"]
    .named_steps["imputer"]
    .statistics_[numeric_features.index("age")]
)

print("Learned median age:", learned_median_age)


learned_tenure_mean = (
    preprocessor
    .named_transformers_["numeric"]
    .named_steps["scaler"]
    .mean_[numeric_features.index("tenure_months")]
)

print("Scaler mean tenure:", round(learned_tenure_mean, 2))

full_data_tenure_mean = model_data["tenure_months"].mean()

print("Full-data mean tenure:", round(full_data_tenure_mean, 2))


print(
    "Missing values after transformation:",
    np.isnan(X_train_transformed.data).sum()
    if hasattr(X_train_transformed, "data")
    and hasattr(X_train_transformed, "tocsr")
    else np.isnan(X_train_transformed).sum()
)
print(preprocessor.get_feature_names_out().tolist())
baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)

print("Baseline Accuracy:",
      round(accuracy_score(y_val, baseline_predictions), 3))

print("Baseline Churn F1:",
      round(f1_score(y_val, baseline_predictions, zero_division=0), 3))


def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor

logistic_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

logistic_accuracy = accuracy_score(
    y_val, logistic_predictions
)

logistic_precision = precision_score(
    y_val, logistic_predictions, zero_division=0
)

logistic_recall = recall_score(
    y_val, logistic_predictions, zero_division=0
)

logistic_f1 = f1_score(
    y_val, logistic_predictions, zero_division=0
)

print("Logistic Regression Results")
print("Accuracy:", round(logistic_accuracy, 3))
print("Precision:", round(logistic_precision, 3))
print("Recall:", round(logistic_recall, 3))
print("F1:", round(logistic_f1, 3))


tree_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)

tree_val_predictions = tree_model.predict(X_val)

tree_train_accuracy = accuracy_score(
    y_train, tree_train_predictions
)

tree_val_f1 = f1_score(
    y_val, tree_val_predictions, zero_division=0
)

print("Decision Tree")
print("Training Accuracy:", round(tree_train_accuracy, 3))
print("Validation Churn F1:", round(tree_val_f1, 3))


rf_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

rf_train_predictions = rf_model.predict(X_train)

rf_val_predictions = rf_model.predict(X_val)

rf_train_accuracy = accuracy_score(
    y_train, rf_train_predictions
)

rf_val_f1 = f1_score(
    y_val, rf_val_predictions, zero_division=0
)

print("Random Forest")
print("Training Accuracy:", round(rf_train_accuracy, 3))
print("Validation Churn F1:", round(rf_val_f1, 3))

depth_results = []

for depth in range(1, 11):
    model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    
    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    val_f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    depth_results.append({
        "Max Depth": depth,
        "Training Accuracy": train_accuracy,
        "Validation F1": val_f1
    })

depth_table = pd.DataFrame(depth_results)

print(depth_table.round(3).to_string(index=False))
best_row = depth_table.loc[
    depth_table["Validation F1"].idxmax()
]
print("Best depth:", best_row["Max Depth"])
print("Best validation F1:", round(best_row["Validation F1"], 3))
cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
logistic_parameters = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}
logistic_grid = GridSearchCV(
    estimator=logistic_model,
    param_grid=logistic_parameters,
    scoring="f1",
    cv=cv_strategy,
    n_jobs=-1
)
logistic_grid.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION")
print("Best parameters:", logistic_grid.best_params_)
print("Best mean CV F1:", round(logistic_grid.best_score_, 3))

logistic_std = logistic_grid.cv_results_["std_test_score"][
    logistic_grid.best_index_
]
print("CV F1 standard deviation:", round(logistic_std, 3))
rf_parameters = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}
rf_grid = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_parameters,
    scoring="f1",
    cv=cv_strategy,
    n_jobs=-1
)
rf_grid.fit(X_train, y_train)
print("\nRANDOM FOREST")
print("Best parameters:", rf_grid.best_params_)
print("Best mean CV F1:", round(rf_grid.best_score_, 3))

rf_std = rf_grid.cv_results_["std_test_score"][
    rf_grid.best_index_
]

print("CV F1 standard deviation:", round(rf_std, 3))

def calculate_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    total_cost = (1200 * fn) + (300 * fp)

    return total_cost
thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

models = {
    "Logistic Regression": logistic_grid.best_estimator_,
    "Random Forest": rf_grid.best_estimator_
}

best_thresholds = {}
validation_costs = {}

for model_name, model in models.items():
    val_probabilities = model.predict_proba(X_val)[:, 1]

    best_cost = float("inf")
    best_threshold = None

    for threshold in thresholds:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        cost = calculate_cost(y_val, val_predictions)

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    best_thresholds[model_name] = best_threshold
    validation_costs[model_name] = best_cost

    print("\n", model_name)
    print("Best validation threshold:", best_threshold)
    print("Lowest validation cost: INR", best_cost)
selected_model_name = min(
    validation_costs,
    key=validation_costs.get
)

print("\nSelected model:", selected_model_name)
print(
    "Selected model validation cost: INR",
    validation_costs[selected_model_name]
)
test_costs = {}
test_results = {}

for model_name, model in models.items():

    chosen_threshold = best_thresholds[model_name]
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= chosen_threshold
    ).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_test, test_predictions, zero_division=0
    )

    recall = recall_score(
        y_test, test_predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, test_predictions, zero_division=0
    )

    total_cost = (1200 * fn) + (300 * fp)
    test_results[model_name] = {
    "tn": tn,
    "fp": fp,
    "fn": fn,
    "tp": tp,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "cost": total_cost
}

    test_costs[model_name] = total_cost
    print(model_name)
    print("Chosen threshold:", chosen_threshold)
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1:", round(f1, 3))
    print("Total test cost: INR", total_cost)
test_churners = int(y_test.sum())
test_non_churners = len(y_test) - test_churners

no_action_cost = 1200 * test_churners
offer_everybody_cost = 300 * test_non_churners

print("REFERENCE POLICY COMPARISON")
print("No-action cost: INR", no_action_cost)
print("Offer-everybody cost: INR", offer_everybody_cost)

for model_name, cost in test_costs.items():
    print(model_name, "test cost: INR", cost)
selected_model = models[selected_model_name]
selected_threshold = best_thresholds[selected_model_name]

selected_probabilities = selected_model.predict_proba(X_test)[:, 1]

selected_predictions = (
    selected_probabilities >= selected_threshold
).astype(int)

selected_tn, selected_fp, selected_fn, selected_tp = (
    confusion_matrix(
        y_test, selected_predictions, labels=[0, 1]
    ).ravel()
)

selected_result = test_results[selected_model_name]

selected_cost = selected_result["cost"]
selected_recall = selected_result["recall"]
selected_f1 = selected_result["f1"]

cost_limit = 0.60 * no_action_cost

print("SELECTED MODEL ACCEPTANCE CHECK")
print("Selected model:", selected_model_name)
print("Test cost: INR", selected_cost)
print("Maximum allowed cost: INR", cost_limit)
print("Recall:", round(selected_recall, 3))
print("F1:", round(selected_f1, 3))

if (
    selected_cost <= cost_limit
    and selected_recall >= 0.55
    and selected_f1 >= 0.50
):
    print("RESULT: All acceptance requirements passed.")
else:
    print("RESULT: One or more acceptance requirements failed.")
best_rf = rf_grid.best_estimator_

rf_preprocessor = best_rf.named_steps["preprocessor"]

rf_feature_names = rf_preprocessor.get_feature_names_out()

rf_importances = best_rf.named_steps["classifier"].feature_importances_

rf_importance_table = pd.DataFrame({
    "feature": rf_feature_names,
    "importance": rf_importances
})
rf_importance_table = rf_importance_table.sort_values(
    by="importance",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(rf_importance_table.head(5).to_string(index=False))

best_logistic = logistic_grid.best_estimator_

logistic_preprocessor = best_logistic.named_steps["preprocessor"]

logistic_feature_names = (
    logistic_preprocessor.get_feature_names_out()
)

logistic_coefficients = (
    best_logistic.named_steps["classifier"].coef_[0]
)

logistic_coefficient_table = pd.DataFrame({
    "feature": logistic_feature_names,
    "coefficient": logistic_coefficients
})

features_to_explain = [
    "numeric__support_calls_90d",
    "numeric__tenure_months",
    "numeric__n_failed_6m"
]

print("\nLOGISTIC REGRESSION COEFFICIENTS")

print(
    logistic_coefficient_table[
        logistic_coefficient_table["feature"].isin(features_to_explain)
    ].to_string(index=False)
)
output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

selected_pipeline = models[selected_model_name]
selected_threshold = best_thresholds[selected_model_name]
model_path = output_dir / "churn_model.joblib"

joblib.dump(selected_pipeline, model_path)

print("\nSaved model to:", model_path)

threshold_path = output_dir / "churn_threshold.txt"

threshold_path.write_text(str(selected_threshold))

loaded_pipeline = joblib.load(model_path)
reloaded_probabilities = loaded_pipeline.predict_proba(X_test)[:, 1]

reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

original_test_probabilities = (
    models[selected_model_name].predict_proba(X_test)[:, 1]
)

original_test_predictions = (
    original_test_probabilities >= selected_threshold
).astype(int)
predictions_match = np.array_equal(
    original_test_predictions,
    reloaded_predictions
)

print("Reloaded predictions match:", predictions_match)

assert predictions_match, "Saved model predictions do not match!"
test_subscriber_ids = model_data.loc[
    X_test.index, "subscriber_id"
]

test_scores = pd.DataFrame({
    "subscriber_id": test_subscriber_ids.values,
    "churn_probability": reloaded_probabilities,
    "churned": y_test.values
})

scores_path = output_dir / "test_scores.csv"

test_scores.to_csv(scores_path, index=False)

print("\nTest scores saved to:", scores_path)
print("Number of test score rows:", len(test_scores))
print(test_scores.head())

assert list(test_scores.columns) == [
    "subscriber_id",
    "churn_probability",
    "churned"
]

assert len(test_scores) == len(X_test)
assert test_scores["subscriber_id"].nunique() == len(test_scores)

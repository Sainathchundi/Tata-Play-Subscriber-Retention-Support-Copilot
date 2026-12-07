
import pandas as pd
import joblib
from pathlib import Path

test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv")

ridge_model = joblib.load(
    "outputs/best_ridge_spend_model.joblib"
)

print("Part B test subscribers:", len(test_scores))

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

test_data = test_scores.merge(
    subscribers[["subscriber_id"] + features],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

print("\nMissing feature values:")
print(test_data[features].isnull().sum())

if test_data[features].isnull().sum().sum() > 0:
    raise ValueError("Missing feature values found. Check the input data.")

test_data["predicted_next_recharge_inr"] = ridge_model.predict(
    test_data[features]
)

test_data["revenue_at_risk_inr"] = (
    test_data["churn_probability"]
    * test_data["predicted_next_recharge_inr"]
)

test_data = test_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

if test_data["segment_name"].isnull().any():
    raise ValueError("Some subscribers do not have a segment name.")

priority_list = test_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

priority_list = priority_list[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
].copy()

Path("outputs").mkdir(exist_ok=True)

priority_list.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

total_revenue_at_risk = priority_list[
    "revenue_at_risk_inr"
].sum()

actually_churned = priority_list["churned"].sum()

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(priority_list.round(2).to_string(index=False))

print("\nSUMMARY")
print("Number of priority subscribers:", len(priority_list))

print(
    "Total revenue at risk (INR):",
    round(total_revenue_at_risk, 2)
)

print("Number who actually churned:", int(actually_churned))

print(
    "Number who did not churn:",
    int(len(priority_list) - actually_churned)
)

assert len(test_scores) == 480
assert len(priority_list) == 15
assert priority_list["subscriber_id"].nunique() == 15

print("\nSaved: outputs/retention_priority.csv")
print("All checks passed!")

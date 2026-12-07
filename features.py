
import pandas as pd


def build_model_features(subscribers, recharges):
    """
    Build the same modelling features used by Part B.

    Cutoff date: 2026-03-31
    Recharge window: 2025-09-30 to 2026-03-31
    """

    # Avoid changing the original DataFrames
    subscribers = subscribers.copy()
    recharges = recharges.copy()

    # Convert recharge_date into datetime
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    cutoff_date = pd.Timestamp("2026-03-31")
    start_date = cutoff_date - pd.DateOffset(months=6)

    # Select recharges within the six-month window
    six_month_recharges = recharges[
        (recharges["recharge_date"] > start_date) &
        (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    # Count successful recharges
    success_counts = (
        six_month_recharges[
            six_month_recharges["status"] == "success"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    # Count failed recharges
    failed_counts = (
        six_month_recharges[
            six_month_recharges["status"] == "failed"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Find the last successful recharge on or before cutoff
    successful_recharges = recharges[
        (recharges["status"] == "success") &
        (recharges["recharge_date"] <= cutoff_date)
    ]

    last_success = (
        successful_recharges
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Calculate recency in days
    recency = (
        cutoff_date - last_success
    ).dt.days.rename("recency_days")

    # Merge recharge features into subscribers
    model_data = subscribers.merge(
        success_counts,
        on="subscriber_id",
        how="left"
    )

    model_data = model_data.merge(
        failed_counts,
        on="subscriber_id",
        how="left"
    )

    model_data = model_data.merge(
        recency,
        on="subscriber_id",
        how="left"
    )

    # Missing recharge counts become zero
    model_data["n_success_6m"] = (
        model_data["n_success_6m"]
        .fillna(0)
        .astype(int)
    )

    model_data["n_failed_6m"] = (
        model_data["n_failed_6m"]
        .fillna(0)
        .astype(int)
    )

    # Keep missing recency as NaN.
    # The model's SimpleImputer handles it later.

    return model_data

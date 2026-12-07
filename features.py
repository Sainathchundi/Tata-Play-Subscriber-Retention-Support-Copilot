
import pandas as pd


def build_model_features(subscribers, recharges):
    """
    Build the same modelling features used by Part B.

    Cutoff date: 2026-03-31
    Recharge window: 2025-09-30 to 2026-03-31
    """
    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    cutoff_date = pd.Timestamp("2026-03-31")
    start_date = cutoff_date - pd.DateOffset(months=6)

    six_month_recharges = recharges[
        (recharges["recharge_date"] > start_date) &
        (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    success_counts = (
        six_month_recharges[
            six_month_recharges["status"] == "success"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )
    failed_counts = (
        six_month_recharges[
            six_month_recharges["status"] == "failed"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )
    successful_recharges = recharges[
        (recharges["status"] == "success") &
        (recharges["recharge_date"] <= cutoff_date)
    ]

    last_success = (
        successful_recharges
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )
    recency = (
        cutoff_date - last_success
    ).dt.days.rename("recency_days")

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

    return model_data

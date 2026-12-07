
import os
import glob
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib

from typing import Literal
from pydantic import BaseModel, ValidationError

from features import build_model_features
from policy_rag import build_collection, retrieve, call_mock

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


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

feature_columns = numeric_features + categorical_features

conn = None
model = None
priority_df = None
segments_df = None
collection = None
model_data = None

POLICY_FILE = "retention_offers_policy.txt"


def get_subscriber_facts(subscriber_id):

    query = """
        SELECT
            s.subscriber_id,
            s.tenure_months,

            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'success'
                        AND date(r.recharge_date) > date('2025-09-30')
                        AND date(r.recharge_date) <= date('2026-03-31')
                        THEN 1 ELSE 0
                    END
                ), 0
            ) AS n_success_6m,

            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'failed'
                        AND date(r.recharge_date) > date('2025-09-30')
                        AND date(r.recharge_date) <= date('2026-03-31')
                        THEN 1 ELSE 0
                    END
                ), 0
            ) AS n_failed_6m,

            CAST(
                julianday('2026-03-31') -
                julianday(
                    MAX(
                        CASE
                            WHEN r.status = 'success'
                            AND date(r.recharge_date) <= date('2026-03-31')
                            THEN date(r.recharge_date)
                        END
                    )
                )
                AS INTEGER
            ) AS recency_days

        FROM subscribers s

        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id

        WHERE s.subscriber_id = ?

        GROUP BY
            s.subscriber_id,
            s.tenure_months
    """

    result = pd.read_sql_query(
        query,
        conn,
        params=(subscriber_id,)
    )

    if result.empty:
        raise ValueError(
            f"Subscriber not found: {subscriber_id}"
        )

    return result.iloc[0]

def build_brief(subscriber_id):

    
    facts = get_subscriber_facts(subscriber_id)

    tenure_months = int(facts["tenure_months"])
    n_failed = int(facts["n_failed_6m"])

    feature_row = model_data[
        model_data["subscriber_id"] == subscriber_id
    ].copy()

    if feature_row.empty:
        raise ValueError(
            f"No model feature row for {subscriber_id}"
        )

    shared_failed = int(
        feature_row.iloc[0]["n_failed_6m"]
    )

    assert n_failed == shared_failed, (
        f"Failed recharge mismatch for {subscriber_id}: "
        f"SQL={n_failed}, shared features={shared_failed}"
    )

    feature_row = feature_row.replace({None: np.nan})

    recalculated_probability = float(
        model.predict_proba(
            feature_row[feature_columns]
        )[0, 1]
    )

    priority_match = priority_df[
        priority_df["subscriber_id"] == subscriber_id
    ]

    if priority_match.empty:
        raise ValueError(
            f"{subscriber_id} is missing from retention_priority.csv"
        )

    expected_probability = float(
        priority_match.iloc[0]["churn_probability"]
    )

    assert round(recalculated_probability, 4) == round(
        expected_probability, 4
    ), (
        f"Probability mismatch for {subscriber_id}: "
        f"model={recalculated_probability:.4f}, "
        f"CSV={expected_probability:.4f}"
    )

    probability = expected_probability

    if probability >= 0.40:
        risk_band = "High"
    elif probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    segment_match = segments_df[
        segments_df["subscriber_id"] == subscriber_id
    ]

    if segment_match.empty:
        raise ValueError(
            f"Segment not found for {subscriber_id}"
        )

    segment = segment_match.iloc[0]["segment_name"]

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    retrieved = retrieve(
        query,
        collection,
        k=3
    )

    if len(retrieved) != 3:
        raise ValueError(
            f"Expected 3 policy chunks, got {len(retrieved)}"
        )

    if not any(
        item["source"] == POLICY_FILE
        for item in retrieved
    ):
        raise ValueError(
            f"{POLICY_FILE} was not included in the top 3 retrieved chunks "
            f"for {subscriber_id}. Retrieved sources: "
            f"{[item['source'] for item in retrieved]}"
        )

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    user_content = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed)}\n"
        f"segment: {segment}\n\n"
        f"POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    system_content = """
RETENTION BRIEF

Return exactly one JSON object and nothing else.

Use only the supplied POLICY CONTEXT.
Do not invent offers, discounts, eligibility rules, or policy sources.
Follow the retention offer rules in the supplied policy.
The JSON must contain:
subscriber_id, risk_band, recommended_action, policy_source.
Use the subscriber_id and risk_band exactly as supplied in FACTS.
The policy_source must be the actual policy filename.
"""

    messages = [
        {
            "role": "system",
            "content": system_content
        },
        {
            "role": "user",
            "content": user_content
        }
    ]

    first_failure_type = None
    brief = None
    attempts = 0

    for attempt in range(1, 4):

        attempts = attempt

        raw_reply = call_mock(messages)

        try:
        
            brief = RetentionBrief.model_validate_json(
                raw_reply
            )

            
            if brief.subscriber_id != subscriber_id:
                raise ValueError(
                    "Returned subscriber_id does not match input"
                )

            if brief.risk_band != risk_band:
                raise ValueError(
                    "Returned risk_band does not match input"
                )

            policy_files = {
                os.path.basename(path)
                for path in glob.glob("data/policies/*.txt")
            }

            if brief.policy_source not in policy_files:
                raise ValueError(
                    "Returned policy_source is not a real policy filename"
                )

            if brief.policy_source != POLICY_FILE:
                raise ValueError(
                    "Retention brief must cite retention_offers_policy.txt"
                )

            if brief.recommended_action.startswith(
                "No supporting policy found"
            ):
                raise ValueError(
                    "No supporting retention offer was found in the context"
                )

            
            break

        except (ValidationError, ValueError, json.JSONDecodeError) as error:

            if first_failure_type is None:
                first_failure_type = type(error).__name__

            if attempt == 3:
                raise RuntimeError(
                    f"Could not validate brief for {subscriber_id} "
                    f"after 3 attempts. Last error: {error}"
                ) from error

            
            messages.append({
                "role": "assistant",
                "content": raw_reply
            })

            messages.append({
                "role": "user",
                "content": (
                    user_content
                    + "\n\nVALIDATION ERROR: "
                    + str(error)
                    + "\nReturn one corrected JSON object only."
                )
            })

    
    record = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(probability, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "attempts": attempts,
        "first_failure_type": first_failure_type,
        "brief": brief.model_dump()
    }

    print(
        f"{subscriber_id}: {risk_band}, "
        f"probability={probability:.4f}, "
        f"action={brief.recommended_action}"
    )

    return record

def main():

    global conn
    global model
    global priority_df
    global segments_df
    global collection
    global model_data

    
    conn = sqlite3.connect("data/tataplay.db")

    subscribers = pd.read_sql_query(
        "SELECT * FROM subscribers",
        conn
    )

    recharges = pd.read_sql_query(
        "SELECT * FROM recharges",
        conn
    )

    
    subscribers = subscribers.replace({None: np.nan})
    recharges = recharges.replace({None: np.nan})

    
    model_data = build_model_features(
        subscribers,
        recharges
    )

    
    model = joblib.load(
        "outputs/churn_model.joblib"
    )

    priority_df = pd.read_csv(
        "outputs/retention_priority.csv"
    )

    segments_df = pd.read_csv(
        "outputs/segments.csv"
    )

    
    collection = build_collection(
        size=400,
        overlap=60
    )

    
    records = []

    for subscriber_id in priority_df["subscriber_id"]:

        record = build_brief(subscriber_id)
        records.append(record)

    
    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/retention_briefs.jsonl"

    with open(output_path, "w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    
    results = pd.DataFrame(records)

    print("\n--- RETENTION COPILOT RESULTS ---")
    print("Total subscribers:", len(results))
    print("Valid briefs:", len(results))

    print("\nRisk band counts:")
    print(results["risk_band"].value_counts().to_string())

    print("\nRecommended action counts:")
    print(
        results["brief"]
        .apply(lambda item: item["recommended_action"])
        .value_counts()
        .to_string()
    )

    print("\nSaved:", output_path)

    conn.close()


if __name__ == "__main__":
    main()

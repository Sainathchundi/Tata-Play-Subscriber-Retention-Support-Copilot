
import pandas as pd
from pathlib import Path

subscribers = pd.read_csv("data/subscribers.csv")
recharges = pd.read_csv("data/recharges.csv")
print("Subscribers Shape:", subscribers.shape)
print("Recharges Shape:", recharges.shape)
print("\nSubscribers Data Types:")
print(subscribers.dtypes)
print("\nRecharges Data Types:")
print(recharges.dtypes)
print("\nSubscribers Missing Values:")
print(subscribers.isnull().sum())
print("\nRecharges Missing Values:")
print(recharges.isnull().sum())

subscribers_missing_percentage = (
    subscribers.isnull().sum() / len(subscribers) * 100
)

recharges_missing_percentage = (
    recharges.isnull().sum() / len(recharges) * 100
)

print("\nSubscribers:")
print(subscribers_missing_percentage.round(2))
print("\nRecharges:")
print(recharges_missing_percentage.round(2))

def create_audit_report(df):

    
    report = pd.DataFrame()

    
    report["Column Name"] = df.columns

    
    report["Data Type"] = df.dtypes.astype(str).values

    
    report["Missing Count"] = df.isnull().sum().values

    
    report["Missing Percentage"] = (
        df.isnull().sum().values / len(df) * 100
    ).round(2)

    
    return report


subscribers_report = create_audit_report(subscribers)
recharges_report = create_audit_report(recharges)

print(subscribers_report.to_string(index=False))
print(recharges_report.to_string(index=False))

print(
    "Subscribers Exact Duplicates:",
    subscribers.duplicated().sum()
)

print(
    "Recharges Exact Duplicates:",
    recharges.duplicated().sum()
)

print(
    "Distinct Subscriber IDs:",
    subscribers["subscriber_id"].nunique()
)

invalid_age = (
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
)

print("Age Values Outside 10-100:", invalid_age.sum())
print(
    "Blank Payment Mode:",
    subscribers["payment_mode"].isnull().sum()
)

print(
    "Blank Next Cycle Recharge:",
    subscribers["next_cycle_recharge_inr"].isnull().sum()
)

print(
    "Distinct City Spellings:",
    subscribers["city"].nunique()
)

print(
    "Distinct Auto Renew Spellings:",
    subscribers["auto_renew"].nunique()
)

number_pattern = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
plain_number = recharges["amount_inr"].astype(str).str.fullmatch(
    number_pattern
)

print(
    "Amount Values That Are Not Plain Numbers:",
    (~plain_number).sum()
)

unknown_subscribers = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)

print(
    "Recharge Rows With Unknown Subscriber IDs:",
    unknown_subscribers.sum()
)

output_folder = Path("output")

output_folder.mkdir(exist_ok=True)

subscribers_report.to_csv(
    output_folder / "subscribers_missing_report.csv",
    index=False
)

recharges_report.to_csv(
    output_folder / "recharges_missing_report.csv",
    index=False
)
summary = pd.DataFrame({

    "Metric": [
        "Subscribers Rows",
        "Subscribers Exact Duplicates",
        "Distinct Subscriber IDs",
        "Blank Age Values",
        "Age Values Outside 10-100",
        "Blank Payment Modes",
        "Distinct City Spellings",
        "Distinct Auto Renew Spellings",
        "Blank Next Cycle Recharge Values",
        "Recharges Rows",
        "Recharges Exact Duplicates",
        "Distinct Recharge IDs",
        "Non-Numeric Amount Values",
        "Distinct Status Spellings",
        "Unknown Subscriber IDs"
    ],

    "Value": [
        len(subscribers),
        subscribers.duplicated().sum(),
        subscribers["subscriber_id"].nunique(),
        subscribers["age"].isnull().sum(),
        invalid_age.sum(),
        subscribers["payment_mode"].isnull().sum(),
        subscribers["city"].nunique(),
        subscribers["auto_renew"].nunique(),
        subscribers["next_cycle_recharge_inr"].isnull().sum(),
        len(recharges),
        recharges.duplicated().sum(),
        recharges["recharge_id"].nunique(),
        (~plain_number).sum(),
        recharges["status"].nunique(),
        unknown_subscribers.sum()
    ]
})

summary.to_csv(
    output_folder / "data_quality_summary.csv",
    index=False
)

print("\nGenerated Reports:")
print("1. output/subscribers_missing_report.csv")
print("2. output/recharges_missing_report.csv")
print("3. output/data_quality_summary.csv")

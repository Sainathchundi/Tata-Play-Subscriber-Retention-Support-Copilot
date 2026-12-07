
import pandas as pd
from pathlib import Path
import shutil
import sqlite3

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
clean_subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
clean_recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
clean_plans = pd.read_csv(CLEAN_DIR / "plans.csv")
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
subscribers = subscribers.drop_duplicates().copy()
print("Rows after exact duplicate removal:", len(subscribers))
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())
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

city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}
subscribers["city"] = subscribers["city"].str.strip().str.lower()
subscribers["city"] = subscribers["city"].replace(city_mapping)
subscribers["city"] = subscribers["city"].str.title()

auto_renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "1": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "0": "No"
}
subscribers["auto_renew"] = subscribers["auto_renew"].str.strip().str.lower()
subscribers["auto_renew"] = subscribers["auto_renew"].replace(auto_renew_mapping)
subscribers.loc[
    (subscribers["age"] < 10) | (subscribers["age"] > 100),
    "age"
] = pd.NA
print("\nCity Counts:")
print(subscribers["city"].value_counts())
print("\nAuto Renew Counts:")
print(subscribers["auto_renew"].value_counts())
print("\nFinal Verification")
print("Total rows:", len(subscribers))
print("Missing age:", subscribers["age"].isna().sum())
print("Missing payment mode:", subscribers["payment_mode"].isna().sum())
print("Churned subscribers:", subscribers["churned"].sum())
churn_percentage = subscribers["churned"].mean() * 100
print("Churn percentage:", round(churn_percentage, 2), "%")
print("\nUnique cities:", sorted(subscribers["city"].dropna().unique()))
print("Unique auto-renew values:",
      sorted(subscribers["auto_renew"].dropna().unique()))
recharges=pd.read_csv('data/raw/recharges.csv')
recharges = recharges.drop_duplicates()
valid_subscriber_ids = subscribers["subscriber_id"]
recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
]
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"].astype("string").str.strip(),
    errors="coerce"
)
invalid_amounts = recharges["amount_inr"].isna()
invalid_amount_count = invalid_amounts.sum()
monthly_amount_mapping = (
    subscribers
    .drop_duplicates(subset=["subscriber_id"])
    .set_index("subscriber_id")["monthly_recharge_inr"]
)
recovered_amounts = recharges["subscriber_id"].map(
    monthly_amount_mapping
)
recharges.loc[invalid_amounts, "amount_inr"] = (
    recovered_amounts[invalid_amounts]
)
print("Recharge amounts rebuilt:", invalid_amount_count)
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
subscribers.to_csv(CLEAN_DIR / "subscribers.csv", index=False)

recharges.to_csv(CLEAN_DIR / "recharges.csv", index=False)

shutil.copy2( RAW_DIR/ "plans.csv", CLEAN_DIR / "plans.csv")

DB_PATH = DATA_DIR / "tataplay.db"
connection = sqlite3.connect(DB_PATH)
clean_subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

clean_recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

clean_plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)
connection.close()
connection = sqlite3.connect(DB_PATH)
sql_file = BASE_DIR / "sql" / "queries.sql"

with open(sql_file, "r") as file:
    sql_text = file.read()
queries = [
    query.strip()
    for query in sql_text.split(";")
    if query.strip()
]

for i, query in enumerate(queries, start=1):
    print(f"\n========== QUERY {i} ==========")
    result = pd.read_sql_query(query, connection)
    print(result)

connection.close()

successful_recharges = clean_recharges[
    clean_recharges["status"] == "success"
].copy()
successful_recharges["amount_inr"] = pd.to_numeric(
    successful_recharges["amount_inr"]
)
merged_data = successful_recharges.merge(
    clean_subscribers[["subscriber_id", "plan_id"]],
    on="subscriber_id",
    how="inner"
)
merged_data = merged_data.merge(
    clean_plans[["plan_id", "plan_name"]],
    on="plan_id",
    how="inner"
)
revenue_summary = merged_data.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    average_recharge=("amount_inr", "mean"),
    unique_subscribers=("subscriber_id", "nunique")
).reset_index()
revenue_summary["average_recharge"] = (
    revenue_summary["average_recharge"].round(2)
)
print(
    revenue_summary[
        revenue_summary["plan_name"] == "Premium"
    ]
)


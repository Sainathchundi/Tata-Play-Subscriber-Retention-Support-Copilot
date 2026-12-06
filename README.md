# Tata Play Subscriber Retention & Support Copilot

## Project Overview

The Subscriber Retention & Support Copilot is an integrated data analytics, machine learning, and AI project designed around a fictional Tata Play subscriber-retention scenario.

The project addresses three major business challenges:

1. **Unreliable subscriber data:** Subscriber and recharge exports contain inconsistencies and data-quality issues, making it difficult to trust the information used for business decisions.
2. **Subscriber churn and revenue risk:** The retention team needs to identify subscribers who are likely to cancel in the next month and estimate the monthly revenue at risk.
3. **Manual customer support:** The support team handles large volumes of free-text tickets and policy-related questions manually.

The goal is to develop one integrated internal tool that addresses these challenges through data engineering, machine learning, customer segmentation, revenue prediction, and AI-powered support.

## Project Objectives

- Audit, clean, store, and query subscriber and recharge data.
- Develop a reliable subscriber churn prediction model.
- Evaluate model performance using appropriate validation techniques and cost-sensitive alert thresholds.
- Segment subscribers based on relevant customer characteristics.
- Predict next-cycle subscriber spending.
- Estimate and rank monthly revenue at risk.
- Build an AI-powered support ticket classification and extraction pipeline.
- Develop a policy question-answering assistant grounded in company policy documents.
- Generate actionable subscriber-retention briefs by combining data, machine learning predictions, customer segments, and policy retrieval.

## Project Structure: Four Connected Parts

### Part A — Data Foundation: Audit, Clean, Store, Query

Create a trusted database from synthetic subscriber and recharge exports.

Key activities:
- Data auditing and quality checks.
- Missing-value and duplicate detection.
- Data cleaning and standardization.
- Database creation and storage.
- SQL queries and data validation.

### Part B — Churn Prediction You Can Trust

Develop a machine-learning model to predict subscribers who may cancel in the next month.

Key activities:
- Feature engineering.
- Data leakage prevention.
- Model training and evaluation.
- Reliable validation rather than relying on a single train-test split.
- Cost-sensitive alert threshold selection.
- Churn probability prediction.

### Part C — Segments, Spend Model and Revenue at Risk

Identify subscriber segments, estimate next-cycle spending, and calculate revenue at risk.

Key activities:
- Customer segmentation.
- Segment profiling.
- Subscriber spend prediction.
- Revenue estimation.
- Combining churn probabilities with predicted spending.
- Creating a ranked revenue-at-risk list.

### Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

Build the AI-powered support and retention intelligence component.

Key activities:
- Support ticket classification.
- Structured ticket information extraction.
- Input and output validation.
- Policy document preparation and retrieval.
- Grounded policy question answering.
- Retention brief generation using outputs from Parts A, B, C, and D.

## Integrated Project Workflow

The four parts form one connected workflow:

1. Part A creates the trusted subscriber database.
2. Part B uses the trusted data to predict subscriber churn.
3. Part C combines customer segmentation and spend predictions to calculate revenue at risk.
4. Part D uses the outputs from the previous parts to generate support responses and actionable retention briefs.

## Dataset Disclaimer

All datasets used in this project are synthetic and fictional.

They are generated using the assignment-provided data generation script and do not represent actual Tata Play subscriber records, policies, services, or pricing.

All monetary values are represented in Indian Rupees (INR).

## Project Duration

The project is designed to be completed over 14 days as one integrated repository.

## Expected Deliverables

- Cleaned and validated subscriber database.
- Churn prediction model and evaluation results.
- Customer segmentation and spend prediction results.
- Ranked revenue-at-risk analysis.
- Support ticket classification and extraction pipeline.
- Policy question-answering assistant.
- Subscriber-retention briefs.
- Reproducible Python environment and documentation.
1. Subscribers Cleaning

Cleaning operation

Rule applied

Result

Duplicate removal

Removed exact duplicate rows

15 rows removed

City standardisation

Trimmed spaces, ignored case and mapped alternative spellings

7 standard cities

Auto-renew standardisation

Mapped different representations to Yes/No

Yes: 1,045; No: 1,355

Invalid age handling

Ages below 10 or above 100 changed to missing

6 additional missing ages

Missing age

Existing missing values retained

104 missing

Missing payment mode

No imputation performed

114 missing

Final subscriber rows: 2,400

Final churned subscribers: 514 (21.42%)

Standard cities: Mumbai, Delhi, Chennai, Bengaluru, Hyderabad, Pune and Kolkata.

2. Recharges Cleaning

Cleaning operation

Rule applied

Result

Duplicate removal

Removed exact duplicate rows

60 rows removed

Unknown subscribers

Removed rows whose subscriber ID does not exist in cleaned subscribers

10 rows removed

Status standardisation

Converted status values to lowercase

success: 11,442; failed: 1,422; pending: 121

Amount conversion

Converted amount_inr to numeric values

364 values required rebuilding

Amount rebuilding

Replaced unconvertible amounts with the subscriber's monthly_recharge_inr

364 values rebuilt

Date parsing

Converted recharge_date into date values

Record the invalid date count from the audit output

Final recharge rows: 12,985

Total successful recharge amount: INR 6,457,573

3. Plans Table

The original plans table was copied unchanged into data/clean/plans.csv.

4. Final Output Files

The three cleaned tables are saved in:

data/clean/subscribers.csv

data/clean/recharges.csv

data/clean/plans.csv

5. Missing Value Policy

Missing values were not imputed in the subscriber cleaning stage. Invalid age values were converted to missing values. Recharge amounts that could not be converted were rebuilt using the corresponding subscriber's monthly recharge amount, as required by the assignment.

### Q1 – Revenue by Plan

Used INNER JOIN to combine the recharges, subscribers and plans tables.

Only successful recharge transactions were considered.

Calculated the following metrics for each plan:

- Total revenue using SUM(amount_inr)
- Average recharge using AVG(amount_inr)
- Unique subscribers using COUNT(DISTINCT subscriber_id)

Grouped results by plan_name and ordered them by total revenue in descending order.

The Premium plan generated the highest successful recharge revenue of INR 1,471,199, with an average recharge of INR 860.35 and 339 unique subscribers.

The Premium plan result was independently verified using pandas groupby.

### Q2 – Subscribers Who Never Successfully Recharged

Used a LEFT JOIN between subscribers and recharges, matching only successful recharge transactions.

Filtered records using `WHERE r.recharge_id IS NULL` to identify subscribers without any successful recharge.

**Results:**
- Subscribers who never successfully recharged: 76
- Subscribers with zero tenure among them: 68

An INNER JOIN would exclude these subscribers because they have no matching successful recharge records.
### Q3 – Ranking Subscribers Within Each City

Calculated the total successful recharge amount for each subscriber using SUM(amount_inr).

Used three SQL window functions:

- RANK(): Assigns the same rank to subscribers with equal recharge totals and leaves gaps after ties.
- DENSE_RANK(): Assigns the same rank to tied subscribers without leaving gaps.
- ROW_NUMBER(): Assigns a unique sequential number to each subscriber. Ties are broken using subscriber_id.

Used PARTITION BY city to restart ranking independently within each city and ORDER BY total DESC to rank the highest recharge amount first.

**Subscribers with RANK() = 1:**

| City | Count |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four subscribers:

| Subscriber | Total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

### Q4 – Running Total of Successful Recharges

Selected successful recharge transactions for subscriber TP00010.

Used the SQL window function:

`SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`

This calculates a cumulative recharge amount in chronological order.

**Results:**
- Subscriber ID: TP00010
- Successful recharge records: 5
- Final running total: INR 2,490

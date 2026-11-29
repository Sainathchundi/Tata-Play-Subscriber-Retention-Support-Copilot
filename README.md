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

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

## Part B – Churn Prediction

### 1. Problem Framing

| Question | Answer |
|---|---|
| What decision will the prediction drive? | Identify subscribers who are likely to churn so that the retention team can contact them before they leave. |
| Who acts, and what do they do differently? | The Tata Play retention team reviews subscribers with high predicted churn risk and prioritizes them for follow-up calls and suitable retention offers. |
| What is the exact target column? | `churned` |
| Is the target a number, category or absent? | It is a binary category: `1` represents a churned subscriber and `0` represents a subscriber who did not churn. Although stored as numbers, it represents a classification target. |
| What does a wrong prediction cost? | A false negative (missing a subscriber who leaves) costs INR 1,200 in lost revenue. A false positive (offering a retention deal to someone who would have stayed) costs INR 300. |

### Class Balance

The cleaned subscriber dataset contains 2,400 subscribers.

| Churn status | Count | Percentage |
|---|---:|---:|
| Churned (1) | 514 | 21.42% |
| Not churned (0) | 1,886 | 78.58% |
| **Total** | **2,400** | **100.00%** |

The dataset has an imbalanced target because only 21.42% of subscribers churned, while 78.58% did not.

Therefore, accuracy alone will not be sufficient to evaluate the model. Recall, precision, F1-score and the business cost of incorrect predictions will also be considered.

The training set is used to fit the model, the validation set is used to compare models and select the decision threshold, and the test set is reserved for final evaluation after all model and threshold decisions are complete.

### Data Leakage Investigation

The model trained with `closure_request_logged` and `next_cycle_recharge_inr` achieved artificially high validation scores because these columns contain information that would not be available at the time the churn prediction is made.

This model cannot be deployed because it relies on future or post-event information, so its validation performance does not represent real-world prediction ability.

### Leakage Experiment Results

| Experiment | Accuracy | Churn F1 |
|---|---:|---:|
| With leakage | 0.983 | 0.961 |
| Without leakage | 0.818 | 0.429 |

The model with leakage achieved artificially high validation performance because it used information unavailable at prediction time. The model without leakage provides a more realistic estimate of performance, although its churn F1-score is below the assignment reference and requires further investigation.

The scaler mean tenure (22.65) differs from the full-data mean (22.46) because the scaler was fitted only on the training dataset, whereas the full-data mean includes training, validation and test records; this prevents information from the validation and test sets from influencing preprocessing.

As the tree depth increases, training accuracy rises while validation performance eventually declines, showing a widening gap between training and unseen data performance. A greedy Decision Tree overfits because it repeatedly selects locally optimal splits that can learn noise and specific patterns in the training data instead of general patterns that work well on new subscribers.

### Hyperparameter Tuning Using Cross-Validation

A five-fold StratifiedKFold cross-validation strategy was used with shuffle=True and random_state=42. GridSearchCV used scoring='f1' and was fitted using training data only.

**Logistic Regression**

- Parameter tested: C = [0.01, 0.1, 1, 10, 100]
- Number of combinations: 5
- Cross-validation fits: 25
- Best parameters: [Insert actual best parameters]
- Best mean CV F1: [Insert actual result]
- CV F1 standard deviation: [Insert actual result]

**Random Forest**

- Parameters tested:
  - n_estimators = [50, 100, 150]
  - max_depth = [3, 4, 5, 6, 8]
  - max_features = [3, 4, 5]
- Number of combinations: 45
- Cross-validation fits: 225
- Best parameters: [Insert actual best parameters]
- Best mean CV F1: [Insert actual result]
- CV F1 standard deviation: [Insert actual result]

**Consistency comparison**

Logistic Regression was more consistent across the five folds because its CV F1 standard deviation was lower than Random Forest's. Lower variation indicates more stable performance across different training and validation fold combinations.

### Model Selection

The model was selected based on its minimum validation cost, calculated using the business costs of missed churners and unnecessary retention offers. Logistic Regression is easier to explain to the retention desk because its predictions can be interpreted through feature contributions, whereas Random Forest combines multiple decision trees and is less straightforward to explain. The final selection balances validation cost with the need for understandable retention decisions. The selected model was then evaluated on the reserved test set using the threshold chosen from validation data.

### Part B — Feature Importance, Model Persistence and Test Scores

#### 1. Random Forest Feature Importance

The five most important features were extracted from the tuned Random Forest model using `feature_importances_` and the preprocessing pipeline's `get_feature_names_out()`.

The importance scores indicate how much each feature contributes to the Random Forest's predictive decisions. They do not indicate whether a feature increases or decreases churn risk.

#### 2. Logistic Regression Coefficients

The signs of selected Logistic Regression coefficients were examined:

- **Support calls:** A positive coefficient indicates that more support calls are associated with higher predicted churn risk.
- **Tenure:** A negative coefficient indicates that longer subscriber tenure is associated with lower predicted churn risk.
- **Failed recharges:** A positive coefficient indicates that more failed recharges are associated with higher predicted churn risk.

These are model associations, not proof of causation. Actual coefficient values were obtained from the fitted model.

#### 3. Model Persistence

The selected fitted pipeline was saved using `joblib.dump()` to `outputs/churn_model.joblib` and reloaded using `joblib.load()`.

Predictions from the reloaded model were compared with the original predictions using `numpy.array_equal()`. The predictions matched exactly.

The selected business threshold was saved separately in `outputs/churn_threshold.txt`.

#### 4. Test Scores

The selected model's churn probabilities and actual churn labels were saved to `outputs/test_scores.csv`, with one row per test subscriber.

#### 5. Leakage Prevention and Data Split Order

The dataset was divided into training, validation and test sets using stratified splitting.

The order of use was:

1. **Training set (60%):** Used to fit imputers, scalers, encoders and model parameters. Cross-validation and hyperparameter tuning were performed using training data only.
2. **Validation set (20%):** Used to compare models, select the alert threshold and calculate validation costs.
3. **Test set (20%):** Kept separate until the model and threshold were selected. Used only for final evaluation, test-score generation and model-persistence verification.

No imputer, scaler or encoder was fitted on test rows, and no threshold search used test rows. The fitted preprocessing pipeline was applied to the test data without refitting.

### Part C — K-means Clustering

K-means clustering was performed using three subscriber features: tenure_months, hours_watched_per_week and monthly_recharge_inr. All 2,400 clean subscribers were included.

The three features were standardised using StandardScaler before clustering. K-means was evaluated for K values from 2 to 8 using `n_init=10` and `random_state=42`.

Inertia decreased as K increased because additional cluster centres allow subscribers to be grouped more closely. K=2 achieved the highest silhouette score, but this alone does not establish the most useful business segmentation.

**Selected K: 4 (provisional).** Four clusters provide a practical balance between the elbow pattern, silhouette results and the need for a manageable number of interpretable subscriber segments. The business usefulness of this choice will be checked by examining the resulting cluster profiles.

### Part C — Cluster Profiles, Business Names and Assignment

The final K-means model used K=4 and assigned all 2,400 clean subscribers to four segments. Churn was used only to describe the resulting segments, not as an input to clustering.

| Cluster | Segment Name | Subscribers | Mean Tenure (Months) | Mean Hours/Week | Mean Monthly Recharge (INR) | Churn Rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Low-Engagement | 593 | 23.58 | 7.08 | 301.33 | 22% |
| 1 | Established-Regular | 543 | 34.16 | 22.24 | 559.73 | 13% |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 11% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 33% |

**Business interpretation and recommended actions:**

- **Low-Engagement:** Subscribers have low weekly viewing and the lowest average recharge. Recommended action: provide relevant content recommendations and suitable plan options to encourage engagement.
- **Established-Regular:** Subscribers have longer tenure and regular viewing. Recommended action: maintain service quality and offer relevant loyalty benefits.
- **Premium:** This segment has the highest average monthly recharge (INR 942.32). Recommended action: prioritise retention through proactive support and suitable premium benefits.
- **At-Risk:** This segment has the highest churn rate (33%) and the lowest average tenure. Recommended action: provide early-tenure onboarding support and proactively resolve service issues.

The Premium segment is the segment with the highest mean monthly recharge. The At-Risk segment is the segment with the highest churn rate.

**Cluster numbers are only labels.** They do not represent an order, ranking or level of customer value.

#### New Subscriber Assignment

A new subscriber with tenure of 4 months, weekly viewing of 15 hours and monthly recharge of INR 520 was assigned manually.

The three features were transformed using the fitted StandardScaler. Euclidean distances were calculated between the scaled subscriber and each fitted K-means centroid.

| Segment | Distance |
|---|---:|
| Low-Engagement | 1.7083 |
| Established-Regular | 2.0937 |
| Premium | 3.1170 |
| At-Risk | 0.1529 |

The nearest centroid belongs to the At-Risk segment (cluster 3). The result agrees with `kmeans.predict()`, confirming the manual assignment.

#### Output File

`outputs/segments.csv` contains 2,400 subscriber assignments with the columns `subscriber_id`, `segment_id` and `segment_name`.
### Part C — Collinearity and Spend Prediction Using Ridge and Lasso

#### A. Correlation Analysis

A correlation matrix was calculated for hours_watched_per_week, hd_hours_per_week, sports_hours_per_week and channels_watched.

The following feature pairs had an absolute correlation greater than 0.9:

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week – hd_hours_per_week | 0.979 |
| hours_watched_per_week – sports_hours_per_week | 0.947 |
| hours_watched_per_week – channels_watched | 0.938 |
| hd_hours_per_week – sports_hours_per_week | 0.927 |
| hd_hours_per_week – channels_watched | 0.921 |

The sports_hours_per_week and channels_watched correlation was 0.891, below the 0.9 threshold.

These results indicate strong multicollinearity among the viewing-related features.

#### B. Spend Prediction

The modelling dataset included only non-churned subscribers with a valid next_cycle_recharge_inr target.

- Non-churned subscribers: 1,886
- Training rows: 1,508
- Test rows: 378
- Split: 80% training and 20% testing
- Random state: 42

Seven input features were used to predict next_cycle_recharge_inr. Each model used a StandardScaler followed by its estimator.

| Model | Best Alpha | Mean CV R² | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:

The retention priority list is generated from Part B test-set subscribers whose actual churn outcomes are already known; therefore, it illustrates the revenue-at-risk ranking method and is not a forward-looking evaluation.

#### Revenue at Risk and Retention Priority

The best Ridge spend prediction pipeline was used to predict next-cycle recharge for all 480 Part B test subscribers, including subscribers who actually churned.

Revenue at risk was calculated as:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

Subscribers were ranked in descending order of revenue at risk, and the top 15 were saved to `outputs/retention_priority.csv`.

**Results:**
- Total revenue at risk for the top 15 subscribers: INR 8,716.53
- Subscribers who actually churned: 12
- Subscribers who did not churn: 3
- Actual churn percentage among the top 15: 80%

The retention priority list is generated from Part B test-set subscribers whose actual churn outcomes are already known; therefore, it illustrates the revenue-at-risk ranking method and is not a forward-looking evaluation.

## Task 1 — Reliable LLM Client

The `llm_client.py` module provides a reusable `call_llm()` function for sending chat messages to the supplied offline mock API or an optional live OpenRouter API.

### Configuration

Mock mode is the default. It uses `mock_llm.post()` and does not require a live API key.

Live mode can be enabled through environment variables:

```bash
export LLM_MODE=live
export OPENROUTER_API_KEY="your-api-key"
```

An optional `LLM_URL` environment variable can override the default OpenRouter endpoint.

No API key is stored in the source code. The live API is not called during the mock demonstrations.

### Request and retry behaviour

The client sends the following payload:

- Model: `openai/gpt-4o-mini`
- Messages: supplied conversation messages
- Temperature: `0.0` by default
- Maximum tokens: `300` by default

The request includes the `Authorization: Bearer ...` and `Content-Type: application/json` headers.

HTTP 429 responses are retried up to three times, with delays of 0.05, 0.10 and 0.20 seconds. HTTP 400, 401 and 404 responses raise an error without retrying. Successful responses return only the assistant's text. If `finish_reason` is `length`, the client issues a warning that the response was truncated by the token limit.

### Mock demonstrations

Run these demonstrations from the repository root using the project virtual environment.

#### (a) Missing authorization and wrong URL

```python
import mock_llm

mock_llm.reset()

# Request without an Authorization header
response = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0,
        "max_tokens": 300
    }
)
print("Missing authorization:", response.status_code)  # 401

mock_llm.reset()

# Request to an incorrect URL
response = mock_llm.post(
    "https://wrong-url.example/chat/completions",
    headers={
        "Authorization": "Bearer mock-key",
        "Content-Type": "application/json"
    },
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0,
        "max_tokens": 300
    }
)
print("Wrong URL:", response.status_code)  # 404
```

Expected results:

```text
Missing authorization: 401
Wrong URL: 404
```

#### (b) Token limit

```python
import mock_llm
from llm_client import call_llm

mock_llm.reset()

answer = call_llm(
    [{"role": "user", "content": "Explain Tata Play in detail."}],
    max_tokens=3
)

print(answer)
```

The mock response should have `finish_reason` equal to `length`. The client returns the available text and issues a warning about the token limit.

#### (c) The model has no memory between separate calls

```python
import mock_llm
from llm_client import call_llm

mock_llm.reset()

# No earlier conversation is supplied.
answer1 = call_llm([
    {"role": "user", "content": "What is my name?"}
])
print("Without history:", answer1)

mock_llm.reset()

# The earlier conversation is included in the messages list.
answer2 = call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}
])
print("With history:", answer2)
```

Expected results:

```text
Without history: I do not know your name.
With history: Your name is Asha.
```

This demonstrates that the client does not maintain conversation memory. The caller must send the relevant conversation history in the `messages` list.

#### (d) Rate-limit retry demonstration

The mock is reset before the test. The first three rate-limited responses are recovered through the retry mechanism.

```python
import mock_llm
from llm_client import call_llm

mock_llm.reset()

# Count every actual call to mock_llm.post().
original_post = mock_llm.post
post_count = 0

def counting_post(*args, **kwargs):
    """Count mock API calls and forward each request."""
    global post_count
    post_count += 1
    return original_post(*args, **kwargs)

mock_llm.post = counting_post

try:
    for i in range(30):
        call_llm([
            {"role": "user", "content": f"Say hello. Request {i + 1}."}
        ])

    print("Successful requests:", 30)
    print("Total post calls:", post_count)

finally:
    mock_llm.post = original_post
```

Expected results:

```text
Successful requests: 30
Total post calls: 33
```

The 33 calls consist of 30 successful requests and 3 additional attempts caused by the three HTTP 429 responses. The retry logic recovers from all three rate limits.

### Result

The client supports offline mock mode and configurable live mode, returns assistant text for successful requests, warns about token truncation, and retries only HTTP 429 responses up to three times.

Four remaining errors: The four misclassified tickets each mention two intents, making it difficult to identify the primary reason for contacting support. I would add more examples containing multiple intents and explicitly instruct the classifier to select the customer's primary requested action, while distinguishing actual requests from negated intentions.

Chain-of-thought: Chain-of-thought prompting is useful when a complex ticket requires comparing several conditions or interpreting a sequence of events. It is unnecessary here because the task has four fixed labels and few-shot prompting already achieves 97.26% accuracy, so additional reasoning would increase token usage without a meaningful benefit.

### Task 3 — Validated Structured Extraction

Created a Pydantic `TicketRecord` model to validate extracted subscriber information, ticket category, urgency, and refund intent. Pydantic automatically converts compatible values, such as the string `"3"` into integer `3`, and rejects invalid urgency values and categories outside the permitted list.

Built a LangChain extraction pipeline using `PydanticOutputParser`. The system prompt includes the parser's format instructions, while the human message contains only the original ticket text. When parsing fails, the pipeline retries up to two times by sending the previous response and a `VALIDATION ERROR:` message back to the model.

Processed all 150 tickets in their original file order. Valid records were saved to `outputs/ticket_extractions.jsonl`. Tickets that remained invalid after three total attempts were marked `manual_review`, allowing the remaining tickets to continue processing.

**Production handling:** Manual-review tickets should be placed in a support-agent review queue. The original ticket and validation errors should be retained, and no automated action should be taken until an agent verifies the extracted information.

### Part D — Retrieval-Augmented Policy Assistant

**Chunking**

Implemented `chunk_text()` with a chunk size of 400 characters and an overlap of 60 characters. Applied chunking to five policy documents, producing 13 chunks.

**Embedding and Vector Storage**

Used ChromaDB with an in-memory client and cosine distance. Used the Sentence Transformer model `all-MiniLM-L6-v2` to generate embeddings. Similarity was calculated as `1 - distance`.

**Retrieval Evaluation**

Evaluated 16 questions from `policy_eval.csv`.

- Top-3 retrieval accuracy: 12/12 answerable questions.
- Top-1 retrieval accuracy: 12/12 answerable questions.
- Keyword baseline accuracy: 9/12.
- Answerable similarity range: 0.334–0.637.
- Mean answerable similarity: approximately 0.51.

**Grounded Answer Generation**

Implemented a similarity threshold of 0.32. Questions below the threshold receive the predefined fallback response without calling the language model.

The grounded prompt instructs the model to answer using only the retrieved policy context. All 12 answerable questions returned the expected facts, while all four unanswerable questions received the fallback response.

The ungrounded prompt returned the same invented response for all 16 questions, demonstrating the importance of retrieval grounding.

**Chunk Size Experiment**

Compared two configurations:

- 400 characters with 60-character overlap: 13 chunks.
- 200 characters with 30-character overlap: 25 chunks.

The larger chunks preserved sufficient context and achieved 12/12 correct facts. Smaller chunks achieved 11/12 correct facts in the top three retrieved chunks and 8/12 grounded answers containing the expected fact.

**Conclusion**

Meaning-based retrieval performed better than keyword matching because it can identify semantically related content despite differences in wording. Larger chunks preserved more surrounding context and improved answer generation reliability.

### Part D — Retention Copilot

**Purpose**

Implemented `copilot.py` with `build_brief(subscriber_id)` to generate policy-grounded retention briefs for the 15 highest-priority subscribers in `outputs/retention_priority.csv`.

**Shared Feature Engineering and SQL**

Reused `build_model_features()` from `features.py`, the same feature-building function used by Part B. Read subscriber and recharge data from `data/tataplay.db` and used SQL to calculate successful and failed recharge counts over the six-month period ending on 31 March 2026, along with recharge recency.

Converted missing SQLite values to `numpy.nan` before scoring so that missing categorical values are handled consistently by the saved model pipeline.

**Churn Probability Verification**

Loaded `outputs/churn_model.joblib` and recalculated each subscriber's churn probability. Compared the recalculated probability with `churn_probability` in `outputs/retention_priority.csv` and asserted that both values matched to four decimal places.

Assigned risk bands using the following thresholds:

- High: probability >= 0.40
- Medium: probability >= 0.20 and < 0.40
- Low: probability < 0.20

Retrieved each subscriber's segment name from `outputs/segments.csv`.

**Policy Retrieval and Brief Validation**

Retrieved the top three policy chunks using the subscriber's risk band, tenure, and six-month failed recharge count. Constructed the model messages with subscriber facts and retrieved policy context.

Used a Pydantic `RetentionBrief` model to validate the subscriber ID, risk band, recommended action, and policy source. Applied a maximum of three attempts, providing the previous response and a `VALIDATION ERROR:` message when validation failed.

Verified that the returned subscriber ID and risk band matched the input and that the policy source was the actual `retention_offers_policy.txt` file.

**Retention Results**

Successfully generated and validated all 15 retention briefs.

| Result | Count |
|---|---:|
| Total subscribers processed | 15 |
| Valid briefs | 15 |
| High risk | 15 |
| Medium risk | 0 |
| Low risk | 0 |
| Auto-renew setup call and grace extension | 5 |
| 15% loyalty discount | 2 |
| Free add-on pack for two months | 8 |

All 15 briefs cited `retention_offers_policy.txt` as their policy source.

The generated records were saved to `outputs/retention_briefs.jsonl`, with one JSON object per subscriber containing the subscriber facts, churn probability, risk band, segment, validation attempts, and validated brief.

**Limitations and Next Steps**

1. **Synthetic dataset:** The project uses synthetic subscriber, recharge, and support data. Results may not represent actual subscriber behaviour or production retention performance.
2. **Single observation window:** Recharge features use a fixed six-month period ending on 31 March 2026. Performance across different months and seasonal patterns has not been evaluated.
3. **Mock language model:** The current implementation uses a deterministic mock model. A real language model may produce different responses and requires additional testing for reliability, latency, and policy compliance.
4. **Test-set priority list:** The 15 subscribers are selected from the held-out test scores for this assignment. A production workflow should generate priorities from current, eligible subscribers using a properly monitored scoring process.
5. **Retrieval threshold margin:** The policy assistant's similarity threshold is relatively close to some answerable-question similarity scores. More policy questions and threshold calibration are needed to reduce unsupported answers and missed retrievals.
6. **Offer eligibility checks:** The current brief generator applies the specified risk, tenure, and failed-recharge rules. Production deployment should also check recent offer acceptance, active offers, coupon conflicts, and retention-desk approval before making an offer.

**Conclusion**

The Retention Copilot connects churn prediction, subscriber segmentation, SQL-based recharge features, policy retrieval, and structured LLM output validation. It generates 15 validated, policy-grounded retention briefs and saves them for downstream review.
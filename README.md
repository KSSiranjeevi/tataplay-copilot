# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository is a four-part capstone project built on **synthetic, fictional** data (no real customer data is used).
The data is made by `generate_data.py`; the language-model calls in Part D use the offline `mock_llm.py`.

| Part | What it does | Status |
|---|---|---|
| A | Audit, clean, store (SQLite) and query the data | Done |
| B | Predict which subscribers will cancel next month | Done |
| C | Segment subscribers, predict spend, rank revenue at risk | Done |
| D | Language-model tools: tickets, policy answers, retention briefs | Done |

Environment used: Windows 10, Python 3.12.7. Library versions are pinned in `requirements.txt`
(pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9).

## Reproduce

Run these commands from the repository root. (Windows PowerShell shown; on macOS/Linux activate with `source .venv/bin/activate`.)

1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `python generate_data.py` (last line must be `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python audit_raw.py` (Part A audit)
6. `python clean_data.py` (Part A cleaning, writes `data/clean/*.csv`)
7. `python store_and_query.py` (Part A database and queries, writes `data/tataplay.db`)

8. `python b1_class_balance.py` (Part B, class balance)
9. `python b2_split_and_leakage.py` (Part B, modelling table, split, leakage experiment; uses `features.py`)
10. `python b3_preprocessing.py` (Part B, preprocessing statistics)
11. `python b4_baselines.py` (Part B, baseline, simple models, depth sweep)
12. `python b5_tuning.py` (Part B, cross-validated tuning; takes a few minutes; uses `tuning.py`)
13. `python b6_threshold.py` (Part B, cost-based threshold, first and only use of the test set)
14. `python b7_explain_persist.py` (Part B, explanations, writes `outputs/churn_model.joblib` and `outputs/test_scores.csv`)
15. `python c1_kmeans.py` (Part C, K-means for K = 2 to 8)
16. `python c2_segments.py` (Part C, segment profile, new-subscriber assignment, writes `outputs/segments.csv`)
17. `python c3_regression.py` (Part C, collinearity, Ridge and Lasso, stability experiment)
18. `python c4_revenue_at_risk.py` (Part C, revenue at risk, writes `outputs/retention_priority.csv`)
19. `python d1_client_demo.py` (Part D, demonstrations of `llm_client.call_llm`)
20. `python d2_classify.py` (Part D, ticket classification with three prompts, writes `outputs/ticket_classification.csv`)
21. `python d3_extract.py` (Part D, validated extraction with retry, writes `outputs/ticket_extractions.jsonl`)
22. `python d4_rag_eval.py` (Part D, policy retrieval and grounded answers, writes `outputs/rag_eval.csv`; the first run downloads the small embedding model once)
23. `python copilot.py` (Part D, the Retention Copilot, writes `outputs/retention_briefs.jsonl`)

Commands for the rest of Part B and for Parts C and D will be added here as those parts are finished.

## Part A

Part A makes the data trustworthy and stores it in a database that Parts B, C and D read.

**No missing value was filled in Part A.** Blank cells stay blank (for example 104 ages, 114 payment modes and 516 next-cycle amounts).
The reason: filling a blank with, say, the average age uses information from the whole table. If that happens before the
train/test split, information from test rows leaks into training and the test score becomes too optimistic.
Filling is therefore done later, inside the Part B pipeline, after the split.

### A1. Set up and generate

Virtual environment `.venv`, libraries installed, `requirements.txt` written with `pip freeze`, `.gitignore` lists `.env`, `.venv/` and `__pycache__/`.
`generate_data.py` printed `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.
`generate_data.py` and `mock_llm.py` are committed unmodified.

### A2. Audit of the raw tables (`audit_raw.py`)

**subscribers.csv: shape (2415, 17)**

| Column | Data type | Missing | Missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv: shape (13055, 6)**

| Column | Data type | Missing | Missing % |
|---|---|---|---|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

**Key audit figures**

| Table | Figure | Value |
|---|---|---|
| subscribers | rows | 2,415 |
| subscribers | exact duplicate rows | 15 |
| subscribers | distinct subscriber_id | 2,400 |
| subscribers | blank age | 99 |
| subscribers | age outside 10-100 | 6 |
| subscribers | blank payment_mode | 116 |
| subscribers | distinct raw city spellings | 22 |
| subscribers | distinct raw auto_renew spellings | 6 |
| subscribers | blank next_cycle_recharge_inr | 516 |
| recharges | rows | 13,055 |
| recharges | exact duplicate rows | 60 |
| recharges | distinct recharge_id | 12,995 |
| recharges | amount_inr values that are not plain numbers | 366 |
| recharges | distinct raw status spellings | 6 |
| recharges | rows whose subscriber_id is not in subscribers | 10 |

### A3 and A4. Cleaning rules and how much each changed (`clean_data.py`)

| Table | Rule | Changed |
|---|---|---|
| subscribers | Remove exact duplicate rows (2,415 to 2,400) | 15 rows |
| subscribers | Standardise city: trim spaces, ignore case, map Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi, Hyd to Hyderabad | 892 values |
| subscribers | Map auto_renew spellings to Yes / No | 695 values |
| subscribers | Age outside 10-100 becomes missing | 6 values |
| recharges | Remove exact duplicate rows | 60 rows |
| recharges | Remove rows whose subscriber does not exist (12,985 rows remain) | 10 rows |
| recharges | Lower-case status (`Success`, `SUCCESS`, `FAILED` become `success`, `failed`) | 5,099 values |
| recharges | Text amounts such as `INR 498` rebuilt as the subscriber's monthly_recharge_inr | 364 values |
| recharges | recharge_date parsed as a date | 12,985 values converted from text to date (no date was invalid) |
| plans | Copied unchanged | 0 |

**Results after cleaning**

| Check | Result |
|---|---|
| Subscribers by city | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| auto_renew | No 1,355 / Yes 1,045 |
| Missing values left | 104 age, 114 payment_mode |
| Churned subscribers | 514 (21.42%) |
| Recharge status | success 11,442 / failed 1,422 / pending 121 |
| Total successful recharge amount | INR 6,457,573 |

Output files: `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`.

### A5. Database and queries (`store_and_query.py`, `sql/queries.sql`)

The three clean tables are written to `data/tataplay.db` with `DataFrame.to_sql`. All queries use successful recharges only, except where the task says otherwise.

**Q1. Revenue by plan** (Premium row confirmed with a pandas groupby)

| plan_name | revenue_inr | avg_amount_inr | subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2. Subscribers who never successfully recharged:** 76 subscribers, of whom 68 have tenure_months = 0.
An INNER JOIN keeps only subscribers that have at least one matching successful recharge. These 76 have none, so an INNER JOIN would silently drop them and nobody would notice they exist.

**Q3. Ranking within a city.** Subscribers with RANK() = 1 per city:

| City | Bengaluru | Chennai | Delhi | Hyderabad | Kolkata | Mumbai | Pune |
|---|---|---|---|---|---|---|---|
| RANK() = 1 | 10 | 10 | 5 | 5 | 2 | 6 | 4 |

ROW_NUMBER() = 1 is exactly one subscriber per city. Kolkata, first four rows:

| subscriber_id | total_inr | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use ROW_NUMBER(), because it returns exactly one subscriber per city; RANK() and DENSE_RANK() give every tied subscriber rank 1, so the list would contain more than one "top spender" in cities with ties.

**Q4. Running total for TP00010:** 5 rows, the running total ends at INR 2,490.

| recharge_id | recharge_date | amount_inr | running_total_inr |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

Part B predicts which subscribers will cancel in April 2026, so the retention desk can act before they do.
It reads `data/clean/subscribers.csv` and `data/clean/recharges.csv` from Part A.

### B1. Frame the problem

| Framing question | Answer |
|---|---|
| What decision does the prediction drive? | Which active subscribers get a retention offer before the April 2026 cycle, and which are left alone. |
| Who acts, and what do they do differently? | The retention desk contacts the flagged subscribers with a retention deal. Without the prediction they would have to contact everyone or no one. |
| What is the exact target column? | `churned` in `data/clean/subscribers.csv` (1 = cancelled in April 2026, 0 = stayed). |
| Is the target a number, a category or absent? | A **category** with two classes (stays / churns), so this is a supervised classification problem. The target exists in the data, so it is not an unsupervised problem. |
| What does a wrong prediction cost? | **Missing a subscriber who then leaves costs INR 1,200** (lost revenue). **Offering a deal to a subscriber who would have stayed costs INR 300.** In the cost formula used later, cost = 1,200 x missed churners + 300 x needless offers. |

**Class balance** (`python b1_class_balance.py`):

| Class | Subscribers | Share |
|---|---|---|
| Stayed (0) | 1,886 | 78.58% |
| Churned (1) | 514 | 21.42% |
| Total | 2,400 | 100% |

Only about one in five subscribers churns, so a model that always says "stays" would already be about 78.6% accurate while catching no churner at all. Accuracy alone is therefore a poor yardstick here, and later tasks use the churn-class F1 and the INR cost.

### B2. Modelling table, split and leakage (`features.py`, `b2_split_and_leakage.py`)

**Modelling table.** `features.py` joins three recharge features to each subscriber, computed from the clean recharges as of 2026-03-31
(window: the last 6 months): `n_success_6m` (successful recharges), `n_failed_6m` (failed recharges) and `recency_days`
(days from 2026-03-31 to the last successful recharge). Subscribers without recharge rows get 0 for both counts;
`recency_days` stays missing when there is no successful recharge (**76 subscribers**).

| Feature type | Count | Columns |
|---|---|---|
| Numeric | 12 | tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days |
| Categorical | 4 | city, plan_id, payment_mode, auto_renew |

**Three-way split** (`train_test_split`: first 20% test with `stratify=y, random_state=42`, then the rest split 75/25 with the same settings):

| Set | Rows | Churners | Purpose |
|---|---|---|---|
| Train | 1,440 | 308 | Fit the preprocessing and the models. |
| Validation | 480 | 103 | Compare models, tune settings and choose the alert threshold. |
| Test | 480 | 103 | One honest final score; it may be used only once, after the model and the threshold are chosen. |

**Leakage.** Using the data dictionary's "Known when" column, two columns do not exist at prediction time and are **not used as features in any model**:
`closure_request_logged` (recorded while the subscriber is leaving, in the label window) and
`next_cycle_recharge_inr` (known only after the next cycle completes; blank if the subscriber left).
Experiment: the same random forest (`n_estimators=100, random_state=42`) with and without these two columns, scored on the validation set
(`next_cycle_recharge_inr` left with its blanks missing and handled by the pipeline's median imputer).

| Features | Accuracy | Churn-class F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without them (the real model) | 0.823 | 0.514 |

The leaky score is not a model I could ship: those two columns are written while or after the subscriber leaves, so in March, when the
prediction must be made, they do not exist and the model could not even be run. The honest ability to predict churn is the second row
(F1 about 0.51), and the high score only shows that the model was shown the answer.

### B3. Preprocessing without leakage (`b3_preprocessing.py`)

One `ColumnTransformer` (built by `make_preprocessor` in `features.py`):
numeric columns get `SimpleImputer(strategy="median")` then `StandardScaler`;
categorical columns get `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")`.
It is **fitted on the 1,440 training rows only** and then only applied to validation and test rows; every later model is a `Pipeline` that contains it.

| What was learned / checked | Value |
|---|---|
| Output columns (12 numeric + 19 one-hot: city 7, plan_id 6, payment_mode 4, auto_renew 2) | 31 |
| Median age learned by the imputer | 38.0 |
| Mean `tenure_months` learned by the scaler (training rows) | 22.65 |
| Mean `tenure_months` of the full data (2,400 rows) | 22.46 |
| Missing values left after the transform (train / validation / test) | 0 / 0 / 0 |

The two tenure means differ because the scaler only sees the 1,440 training subscribers, which are a random 60% sample of the 2,400,
so its mean is slightly different from the mean over everybody; using the full-data mean would let validation and test rows influence the preprocessing.

### B4. Baseline, simple models and overfitting (`b4_baselines.py`)

All models are `Pipeline`s (preprocessing + model), fitted on the training rows and scored on the **validation** set. The test set is not used here.

| Model (validation set) | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|---|
| Majority-class baseline (always "stays") | 0.785 | n/a | 0.000 | 0.000 |
| Logistic regression (`max_iter=1000`) | 0.833 | 0.646 | 0.495 | 0.560 |

| Model | Training accuracy | Validation F1 (churn) |
|---|---|---|
| Decision tree, no depth limit (`random_state=42`) | 1.000 | 0.459 |
| Random forest, 100 trees (`random_state=42`) | 1.000 | 0.514 |

**Decision-tree depth sweep**

| max_depth | Training accuracy | Validation F1 (churn) |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| **6** | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Validation F1 is best at depth 6 (0.545) and then falls to 0.440 at depth 10, while training accuracy keeps rising from 0.815 to 0.957.
The widening gap shows overfitting: deeper trees memorise the training subscribers, noise included, instead of learning patterns that carry over to new subscribers.
A greedy tree overfits because it always takes the split that is best for the training rows right now and keeps splitting until the leaves are almost pure, so with no depth limit it ends up with one leaf per few subscribers (training accuracy 1.000).

### B5. Tuning with cross-validation (`tuning.py`, `b5_tuning.py`)

Both searches use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `GridSearchCV(..., scoring="f1")` on the **1,440 training rows only**.
(The validation and test rows are not used.) Each model is a `Pipeline` with the preprocessor inside, so the preprocessing is re-fitted inside every fold.

| | Logistic regression | Random forest (`random_state=42`) |
|---|---|---|
| Grid | C in {0.01, 0.1, 1, 10, 100} | n_estimators in {50, 100, 150} x max_depth in {3, 4, 5, 6, 8} x max_features in {3, 4, 5} |
| Combinations | 5 | **45** |
| Model fits (combinations x 5 folds) | 25 | **225** |
| Best parameters | C = 100 | max_depth = 8, max_features = 5, n_estimators = 100 |
| Best mean CV F1 | 0.507 | 0.439 |
| Standard deviation of F1 across folds | 0.035 | 0.061 |

For logistic regression the mean CV F1 is 0.415 for C = 0.01, 0.500 for C = 0.1, 0.503 for C = 1, 0.505 for C = 10 and 0.507 for C = 100,
so every C of 0.1 or more is within 0.01 of the best; the best value sits at the edge of the grid, so the choice of C matters little above 0.1.

**Which model is more consistent?** Logistic regression (standard deviation 0.035, against 0.061 for the forest).
This matters because a small spread means the score hardly depends on which subscribers happened to land in which fold,
so the cross-validated number is a more trustworthy estimate of how the model will behave on subscribers it has not seen.

### B6. Alert threshold by cost, then one test evaluation (`b6_threshold.py`)

The cost of an alert policy is **INR 1,200 x missed churners + INR 300 x needless offers**.
For each tuned model (the best estimators from B5), the churn probabilities come from `predict_proba` on the **validation** set;
a subscriber is flagged when the probability is at least the threshold. Every threshold from 0.10 to 0.90 in steps of 0.05 was tried
(if two thresholds tie, the lower one is taken):

| Threshold | Logistic regression (validation cost, INR) | Random forest (validation cost, INR) |
|---|---|---|
| 0.10 | 65,400 | 76,800 |
| 0.15 | 61,200 | 63,600 |
| 0.20 | **56,400** | 55,800 |
| 0.25 | 60,600 | 54,300 |
| 0.30 | 61,500 | **53,100** |
| 0.35 | 62,400 | 58,800 |
| 0.40 | 63,900 | 58,200 |
| 0.45 | 66,600 | 66,000 |
| 0.50 | 72,300 | 75,600 |
| 0.55 | 75,300 | 89,700 |
| 0.60 | 79,500 | 100,500 |
| 0.65 | 80,400 | 107,100 |
| 0.70 | 85,800 | 109,200 |
| 0.75 | 88,500 | 118,800 |
| 0.80 | 91,800 | 122,400 |
| 0.85 | 98,400 | 122,400 |
| 0.90 | 109,200 | 123,600 |

Cheapest validation thresholds (chosen on **my own** validation curve): logistic regression **0.20** (INR 56,400), random forest **0.30** (INR 53,100).
The curve is fairly flat near the bottom, so the cheapest threshold can shift by a notch on another library build.

**Test set, used once, after both thresholds and the model choice were fixed** (480 subscribers, 103 churners):

| Policy / model | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) | % of no-action |
|---|---|---|---|---|---|---|---|---|---|
| No action (reference) | 377 | 0 | 103 | 0 | n/a | 0 | 0 | 123,600 | 100% |
| Offer everybody (reference) | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 | 91% |
| Logistic regression (threshold 0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41% |
| **Random forest (threshold 0.30), selected** | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44% |

**Choice of model (made on the validation cost, not on the test result).** I selected the random forest because it has the lower validation cost
(INR 53,100 against INR 56,400 for logistic regression). On the test set logistic regression happened to be a little cheaper (INR 51,000 against 54,900),
but that gap is small next to the noise visible in the nearly flat validation cost curves, and switching models after looking at the test result would turn the test set into a selection tool.
Logistic regression is easier to explain to the retention desk, because every feature has one signed coefficient, whereas the forest can only be described through feature importances;
however, the forest sends fewer needless offers (67 against 102, precision 0.525 against 0.457), which is where the retention budget is spent, so I accept the extra complexity and explain it with importances in B7.
On the test set the selected forest costs 44% of the no-action cost (limit 60%, INR 74,160), with recall 0.718 (minimum 0.55) and F1 0.607 (minimum 0.50), so all three bars are cleared with headroom.

### B7. Explain, persist and score (`b7_explain_persist.py`)

**(a) Explanations.** Feature names come from the pipeline's `get_feature_names_out()`. Importance says how much a feature matters, not in which direction;
the direction comes from the logistic-regression coefficients (numeric features are standardised, so their sizes are comparable).

| Random-forest feature (top five) | Importance | Business reading |
|---|---|---|
| support_calls_90d | 0.196 | Subscribers who keep phoning support are having problems; this is the strongest warning sign. |
| recency_days | 0.091 | A long time since the last successful recharge means the subscriber is drifting away. |
| tenure_months | 0.082 | Newer subscribers have not built a habit yet and leave more easily. |
| n_success_6m | 0.079 | Fewer successful recharges in six months means less engagement. |
| hd_hours_per_week | 0.067 | How much HD content a subscriber watches reflects how much value they get. |

| Logistic-regression feature | Coefficient | Sign | Business reading |
|---|---|---|---|
| support_calls_90d | +1.07 | positive | More support calls, higher churn risk. |
| tenure_months | -0.51 | negative | Longer-standing subscribers are less likely to leave. |
| n_failed_6m | +0.21 | positive | Failed recharges (payment trouble) raise churn risk. |

**(b) Persist.** The selected model (the random forest, chosen on validation cost) was saved with `joblib.dump` to `outputs/churn_model.joblib` (about 1.5 MB),
reloaded with `joblib.load`, and the reloaded pipeline gave **identical** test probabilities and identical alert decisions (threshold 0.30) to the original.
The file must be loaded with the same scikit-learn version that is pinned in `requirements.txt`.

**(c) Scores.** `outputs/test_scores.csv` has one row per **test** subscriber (480 rows) with the columns `subscriber_id`, `churn_probability` and `churned`
(`churned` is the true outcome from the data, kept next to the model's probability).

**(d) No test rows were seen when fitting or choosing.** No imputer, scaler, encoder or threshold search saw test rows. Order in which the three sets were used:

| Step | Set | Used for |
|---|---|---|
| 1 | Train (1,440) | Fit the preprocessor, the baselines and both tuned models, including the cross-validation inside the training rows (B3 to B5). |
| 2 | Validation (480) | Probabilities, the cost curve, the cheapest threshold per model, and the choice of model (B6). |
| 3 | Test (480) | Used once, after the thresholds and the model were fixed: one evaluation (B6) and the scores written in B7. |

The two leakage columns (`closure_request_logged`, `next_cycle_recharge_inr`) are excluded from every model except the deliberate leakage experiment in B2.

## Part C

Part C reads `data/clean/subscribers.csv` (Part A) and `outputs/test_scores.csv` (Part B).

### C1. K-means clustering (`c1_kmeans.py`)

Columns used: `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr`, for all 2,400 clean subscribers, standardised with `StandardScaler`
(so no column dominates because its numbers are bigger). `KMeans(n_clusters=K, n_init=10, random_state=42)` for K = 2 to 8.
The churn label is not used to build the segments.

| K | Inertia | Fall from K-1 | Silhouette |
|---|---|---|---|
| 2 | 3,728.2 | - | 0.420 |
| 3 | 2,813.0 | 915.3 | 0.346 |
| 4 | 2,193.9 | 619.0 | 0.340 |
| 5 | 1,781.1 | 412.8 | 0.343 |
| 6 | 1,502.5 | 278.6 | 0.344 |
| 7 | 1,292.8 | 209.6 | 0.364 |
| 8 | 1,191.4 | 101.4 | 0.336 |

**Reading the elbow.** Inertia falls steeply up to K = 4 and the falls then get smaller (619, 413, 279, 210, 101), so the bend is gradual and sits around K = 4 to 5.
The silhouette scores for K = 3, 4 and 5 (0.346, 0.340, 0.343) are practically equal, so silhouette cannot separate them.

**Chosen K = 4** (from {3, 4, 5}): K = 4 sits at the bend of the inertia curve, its silhouette is as good as that of K = 3 and K = 5,
and four segments are enough to name a Premium group and an At-Risk group plus two more groups that the retention desk can treat differently, without splitting subscribers into groups too small to act on.

**Why neither fact alone picks K.** K = 8 always has lower inertia than K = 2 because inertia is the total squared distance from each subscriber to its nearest centre:
every extra centre can only bring points closer (with one centre per subscriber it would be zero), so inertia falls with every K and its minimum says nothing about the right K.
K = 2 has the best silhouette here most likely because the subscribers form one broad cloud with no clear gaps, so every further split cuts through a dense region and lowers the score;
but two segments are too coarse to guide different actions, so the best silhouette does not pick K either, and the choice needs the elbow, the silhouette and business interpretability together.

### C2. Profile, name and assign (`c2_segments.py`)

K = 4, fitted exactly as in C1. The churn label is used **only to describe** the segments afterwards, never to build them.
**Cluster numbers (0 to 3) are only labels and have no order**: segment 0 is not "lower" or "worse" than segment 3, and the numbers can change on another machine,
so the code names segments by their characteristics, not by their number.

| Segment (cluster no.) | Subscribers | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---|---|---|---|---|---|---|
| **Premium** Heavy Viewers (2) | 480 | 34.2 | 33.6 | 942.3 | 11% | Protect and reward: early-renewal perks and a named contact; do not discount. |
| Loyal Engaged Regulars (1) | 543 | 34.2 | 22.2 | 559.7 | 13% | Keep them engaged: personalised content and a gentle upgrade path. |
| Low-Spend Light Viewers (0) | 593 | 23.6 | 7.1 | 301.3 | 22% | Low-cost nudges: viewing recommendations and value packs to raise usage. |
| **At-Risk** Newcomers (3) | 784 | 6.3 | 14.9 | 513.5 | 33% | Act first: onboarding call and a retention offer in the first months. |

Naming rule: **Premium** is the segment with the highest mean monthly recharge; **At-Risk** is the segment with the highest churn rate;
of the other two, the one with more weekly viewing hours is "Loyal Engaged Regulars" and the other "Low-Spend Light Viewers".

**New subscriber assigned by hand** (tenure 4 months, 15 hours per week, monthly recharge INR 520):

1. Scale with the fitted scaler: (value - mean) / standard deviation gives (-1.206, -0.323, -0.143).
2. Euclidean distance to every centroid (square root of the sum of squared differences):

| Segment | Distance |
|---|---|
| At-Risk Newcomers (3) | **0.153** |
| Low-Spend Light Viewers (0) | 1.708 |
| Loyal Engaged Regulars (1) | 2.094 |
| Premium Heavy Viewers (2) | 3.117 |

3. The nearest centroid is the At-Risk segment (distance 0.153, the next nearest is 1.708), and `kmeans.predict` agrees.
This makes sense: a subscriber with only 4 months of tenure looks like the newcomers who churn most.

`outputs/segments.csv` has 2,400 rows with the columns `subscriber_id`, `segment_id`, `segment_name`.

### C3. Collinearity, and a spend model with Ridge and Lasso (`c3_regression.py`)

**(a) Collinearity.** Correlation matrix of the four viewing columns (all 2,400 subscribers):

| | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation above 0.9: hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921.
(sports-channels, 0.891, is below the line.)

**(b) Spend model.** Only subscribers with `churned = 0` (1,886 rows, none with a missing target) are used to predict `next_cycle_recharge_inr` from the seven features
monthly_recharge_inr, tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched and support_calls_90d.
`train_test_split(test_size=0.2, random_state=42)` gives 1,508 training and 378 test rows. Each model is a `Pipeline` of `StandardScaler` then the model;
alpha for Ridge and for `Lasso(max_iter=10000)` was chosen with `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100} on the training rows.

| Model | Best alpha | Cross-validated R2 | Test R2 | Test MAE (INR) | Test RMSE (INR) |
|---|---|---|---|---|---|
| Linear regression | - | 0.994 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.994 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.994 | 0.993 | 20.11 | 24.65 |

The three models predict equally well, because next-cycle recharge is almost entirely determined by the current monthly recharge.

**(c) What Lasso removes.** The coefficients that are exactly zero in the Lasso model are **tenure_months, hours_watched_per_week and channels_watched**
(for hours_watched_per_week a printed `-0.000` is a negative zero, i.e. exactly zero).
Lasso adds a penalty equal to the sum of the absolute coefficient sizes, so it keeps a feature only if it brings information that the other features do not already bring.
`hours_watched_per_week` and `channels_watched` are almost copies of `hd_hours_per_week` and `sports_hours_per_week` (correlations 0.979, 0.947, 0.938, 0.921),
so once those two are in the model they add nothing, and setting their coefficients to zero costs almost no accuracy but lowers the penalty
(`tenure_months` carries no signal beyond `monthly_recharge_inr`: its coefficient is only 0.008 even without a penalty).

| Feature (standardised) | Linear regression | Ridge | Lasso |
|---|---|---|---|
| monthly_recharge_inr | 269.90 | 269.90 | 269.60 |
| tenure_months | 0.01 | 0.01 | 0 |
| hours_watched_per_week | -5.19 | -5.18 | 0 |
| hd_hours_per_week | 33.83 | 33.83 | 30.98 |
| sports_hours_per_week | 25.16 | 25.16 | 23.87 |
| channels_watched | 0.98 | 0.98 | 0 |
| support_calls_90d | -1.03 | -1.03 | -0.93 |

**(d) Stability experiment.** Five random 80% subsamples of the training rows (`X_train.sample(frac=0.8, random_state=k)`, k = 0 to 4);
`StandardScaler` + `LinearRegression` and `StandardScaler` + `Ridge(alpha=30)` were refitted on each, and the coefficient of `hours_watched_per_week` (on standardised data) was recorded:

| k | 0 | 1 | 2 | 3 | 4 | Standard deviation (np.std, ddof=0) |
|---|---|---|---|---|---|---|
| Linear regression | -5.73 | -1.71 | -4.84 | -7.74 | -4.73 | **1.95** |
| Ridge (alpha = 30) | 13.26 | 15.55 | 13.58 | 13.02 | 13.79 | **0.90** |

**Standard-deviation convention: the population standard deviation (`np.std`, `ddof=0`) is used.**
With the sample standard deviation (`ddof=1`) the values would be 2.17 (linear) and 1.00 (Ridge).
Ridge is clearly more stable. When features are strongly correlated, the model can move weight between near-duplicate features without changing its predictions much,
so the coefficient of one of them swings from subsample to subsample (here between -7.74 and -1.71 for linear regression, and it even changes sign compared with Ridge).
Therefore an individual coefficient of a correlated feature should not be trusted as "the effect of that feature"; the predictions are reliable, the individual coefficients are not,
and if coefficients must be interpreted, regularise (Ridge or Lasso) or remove redundant features first.

### C4. Revenue at risk (`c4_revenue_at_risk.py`)

For all 480 Part B **test** subscribers (including those who left), the next-cycle recharge is predicted with the best Ridge pipeline of C3 (alpha = 0.01), and
`revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr`, where `churn_probability` comes from `outputs/test_scores.csv` (the selected random forest).
The 15 subscribers with the highest revenue at risk are written to `outputs/retention_priority.csv`
(columns `subscriber_id`, `churn_probability`, `predicted_next_recharge_inr`, `revenue_at_risk_inr`, `segment_name`, `churned`).

| Rank | subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---|---|---|---|---|---|
| 1 | TP00798 | 0.82 | 973.55 | 796.00 | Premium Heavy Viewers | 1 |
| 2 | TP02346 | 0.73 | 1,012.06 | 735.79 | Premium Heavy Viewers | 1 |
| 3 | TP02228 | 0.58 | 1,194.10 | 695.89 | Premium Heavy Viewers | 1 |
| 4 | TP00923 | 0.53 | 1,298.76 | 690.81 | Premium Heavy Viewers | 1 |
| 5 | TP00986 | 0.70 | 908.66 | 640.20 | At-Risk Newcomers | 1 |
| 6 | TP00453 | 0.58 | 1,037.07 | 597.15 | At-Risk Newcomers | 1 |
| 7 | TP00061 | 0.69 | 866.39 | 596.67 | At-Risk Newcomers | 1 |
| 8 | TP01620 | 0.65 | 893.39 | 583.63 | At-Risk Newcomers | 1 |
| 9 | TP00188 | 0.66 | 784.09 | 515.33 | Loyal Engaged Regulars | 1 |
| 10 | TP02317 | 0.44 | 1,116.04 | 494.27 | Premium Heavy Viewers | 1 |
| 11 | TP01548 | 0.37 | 1,320.75 | 483.71 | Premium Heavy Viewers | 0 |
| 12 | TP01015 | 0.40 | 1,195.13 | 480.60 | Premium Heavy Viewers | 0 |
| 13 | TP00834 | 0.65 | 726.82 | 473.37 | At-Risk Newcomers | 1 |
| 14 | TP00447 | 0.44 | 1,059.25 | 469.76 | At-Risk Newcomers | 0 |
| 15 | TP02113 | 0.75 | 621.59 | 463.35 | Loyal Engaged Regulars | 1 |

The 15 together carry **INR 8,717** of revenue at risk, and **12 of the 15 actually churned** (the base rate in the test set is 21%; the requirement is at least 9).

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
One more caveat: the Ridge spend model was fitted on churn-free subscribers from the whole data set (its own 80/20 split from C3, not Part B's split),
so some Part B test subscribers' own next-cycle recharge values were seen by the spend model; this affects only the predicted recharge, not the churn probability.

## Part D

Part D builds the language-model side of the Copilot around the supplied offline `mock_llm.py`.
Everything runs offline: no key, no network and no cost.

### D1. A reliable client for the chat API (`llm_client.py`, `d1_client_demo.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` in `llm_client.py`:

- builds the headers (`Authorization: Bearer ...` and `Content-Type: application/json`) and the payload (model `openai/gpt-4o-mini`, messages, temperature, max_tokens);
- calls `mock_llm.post(mock_llm.URL, headers=..., json=...)` by default and returns the text only when the status code is **200**;
- on **429** (rate limited) it retries at most **3 times**, waiting `BASE_DELAY x 2**n` seconds before retry number n (n = 0, 1, 2; `BASE_DELAY = 0.05`), and raises `LLMError` if it is still rate limited;
- on **400, 401 and 404** it raises `LLMError` immediately, **without retrying** (retrying cannot fix a bad request, a missing key or a wrong address);
- writes a warning to the log when `finish_reason` is `"length"` (the reply was cut off) and keeps the value in `llm_client.stats["last_finish_reason"]`;
- has a docstring for every function; `llm_client.stats` counts posts, rate-limited responses and recovered ones.

**Switching to a real endpoint (configuration only).** Set the environment variable `LLM_MODE=live`: the same `call_llm` then uses `requests.post`
(timeout 30 s) against the endpoint in `LLM_URL` (by default the address the mock imitates) with the key read from the environment variable `LLM_API_KEY`.
The code never contains a key. For example, in PowerShell: `$env:LLM_MODE = "live"; $env:LLM_API_KEY = "<your key>"`.
No live call was made while preparing this project; I only checked the switch by pointing it at a stand-in for `requests.post`.

**Demonstrations** (`python d1_client_demo.py`; `mock_llm.reset()` is called before each):

| Demonstration | Result |
|---|---|
| (a) Request with no Authorization header | **401** "Missing or invalid Authorization header", raised after **1** post (not retried) |
| (a) Request to a wrong URL | **404** "Not Found", raised after **1** post (not retried) |
| (a) Request with no messages (extra) | **400**, raised after 1 post |
| (b) `max_tokens=3` | reply `'I am'`, `finish_reason` = **"length"** |
| (c) "What is my name?" on its own | `I do not know your name.` |
| (c) Same question after sending "My name is Asha." and an assistant reply in the same messages list | `Your name is Asha.` |
| (d) 30 simple calls after a reset | **3** rate-limited responses (the 9th, 18th and 27th post), all **recovered** by the retry; **33** calls to `post` in total |

The model has no memory: every call is independent, so anything the model should remember must be sent again in the `messages` list.

### D2. Prompt design and few-shot classification (`d2_classify.py`)

Chain: `ChatPromptTemplate.from_messages([("system", ...), ("human", "{ticket}")]) | classify | StrOutputParser()`, where `classify` is a plain Python function:
it receives the prompt value, turns `prompt_value.to_messages()` into chat messages (message type `system`, `human`, `ai` becomes role `system`, `user`, `assistant`), calls `call_llm` and returns the text.
The human message is exactly the ticket text. The four `...` tickets were dropped, so **146 readable tickets** were classified with each prompt, calling `mock_llm.reset()` before each run.

| Prompt | System message |
|---|---|
| **Weak** | `TICKET CLASSIFIER. Classify the ticket.` |
| **Strong zero-shot** | Marker `TICKET CLASSIFIER`, a role (customer-support agent for a satellite TV provider), the task (classify each ticket into exactly one category), exactly the four allowed labels (billing, signal, plan_change, cancellation), the instruction "Respond with only the label, in lower case, and nothing else", and the constraint "Do not create new labels". |
| **Few-shot** | The strong prompt plus the 13 examples of `data/raw/few_shot_examples.csv`, each written as `Ticket: <text>` on one line and `Label: <label>` on the next (the format the mock reads). |

| Prompt | Outputs that are one of the four valid labels | Correct against `true_category` | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak | **0 of 146** | 0 | 0.00% | 18 |
| Strong zero-shot | **146 of 146** | **123** | **84.25%** | 18 |
| Few-shot | **146 of 146** | **142** | **97.26%** | 18 |

The weak prompt never returns a bare label: it answers in a sentence, for example `This looks like a cancellation ticket because the customer mentions cancel.`, so none of its outputs can be used as a category.
`outputs/ticket_classification.csv` has the columns `ticket_id`, `true_category`, `zero_shot`, `few_shot` (146 rows).

**The four tickets few-shot still gets wrong**

| Ticket | Text | True | Few-shot said |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

**What they have in common:** each ticket mentions **two intents** (a recharge and a plan change; a cancellation and a signal problem; a refusal to cancel and a signal problem),
and the classifier picks the wrong one, including when the ticket says the customer does *not* want to cancel.
**How I would fix them:** add a few mixed-intent examples to the prompt, including negated ones such as "I do not want to cancel, but there is no signal", labelled with the intent the customer wants handled,
and add a rule such as "label the problem the customer asks us to solve, not things they say they do not want or have already resolved".
If mixed tickets stay common, let the model return a primary and a secondary label, or send ambiguous tickets to a human.

**Chain-of-thought prompting** (asking the model to reason step by step before it answers) is worth its extra tokens, cost and delay when the answer needs several reasoning steps,
such as arithmetic, comparing conditions or combining facts, where a direct answer is often wrong.
It is not needed here because classification is a single-step choice among four labels, and few-shot examples already lift accuracy from 84% to 97%, so extra reasoning text would add cost without fixing the real weakness (the mixed-intent tickets).

### D3. Validated structured extraction with retry and graceful failure (`d3_extract.py`)

`TicketRecord` (Pydantic): `subscriber_id` (optional string), `category` (one of billing, signal, plan_change, cancellation, other),
`urgency` (integer with `Field(ge=1, le=5)`) and `wants_refund` (boolean).

**What Pydantic does with three hand-made inputs**

| Input | What happens | Field and error type reported |
|---|---|---|
| `urgency="3"` (a string) | Converted to the integer `3` | none (accepted) |
| `urgency=9` | `ValidationError` | field `urgency`, error type `less_than_equal` |
| `category="refund"` | `ValidationError` | field `category`, error type `literal_error` |

**The chain:** `prompt | extract | PydanticOutputParser(pydantic_object=TicketRecord)`.
The system message starts with `TICKET EXTRACTOR` and contains `parser.get_format_instructions()`, inserted with the prompt's `partial` method;
the human message is **exactly the ticket text** (no prefix, no suffix); `extract` is a plain function that calls `call_llm`.

**Retry and graceful failure.** When the parser raises `OutputParserException`, the pipeline retries up to **2 times**: it appends the model's bad reply as an assistant message
and a user message starting with `VALIDATION ERROR:` followed by the error text, so the model can correct itself.
A ticket that still fails is **not** allowed to crash the run: it is recorded with status `manual_review` and the loop carries on.
All **150 tickets** were processed in file order after `mock_llm.reset()`; `outputs/ticket_extractions.jsonl` has one line per ticket
(`ticket_id`, `status`, `attempts`, and the record as a JSON object or `null`).

| Outcome | Tickets |
|---|---|
| Valid on the first attempt | **118** |
| Valid after one retry | **28** |
| `manual_review` (still failing after the retries; the four `...` tickets, 3 attempts each) | **4** |

**First-attempt failures: 32 in total**

| Kind | Count | Detail |
|---|---|---|
| Reply is not valid JSON | 16 | 12 wrapped in chatty prose ("Sure! Here is the extracted record: ...") and 4 unreadable tickets (the model answers that it cannot extract anything) |
| Valid JSON that breaks the schema | 16 | 6 with `urgency` 7 (outside 1 to 5) and 10 with a `category` outside the allowed list (for example "Billing Issue") |

The pipeline recovered from **23 rate-limited responses** on the way. Among the 146 valid records, **31** have `wants_refund` true and **75** have a null `subscriber_id`
(many tickets do not mention a subscriber ID, which is why `subscriber_id` is optional).
The 28 retried tickets were all fixed by one retry, because the retry message tells the model exactly what was wrong.

**What this pipeline would do with `manual_review` tickets in production:** they would not be acted on automatically.
They would go to a human review queue together with the raw ticket text, the bad replies and the error messages, so that an agent reads them,
and the share of `manual_review` tickets would be monitored: a sudden rise would signal a prompt, model or data problem.

### D4. Retrieval-augmented policy assistant (`rag.py`, `d4_rag_eval.py`)

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)`: chunks start at positions 0, 340, 680, ... (every `size - overlap` characters), each is `text[start:start+size]`,
and a start position is used only while `start + overlap < len(text)`, so no chunk consists only of text already covered by the previous one.

| Policy file | Chunks (400/60) |
|---|---|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |
| **Total** | **13** |

**(b) Embed and store.** `chromadb.Client()` (in memory), one collection with **cosine** distance (`configuration={"hnsw": {"space": "cosine"}}`; similarity is reported as 1 - distance),
unique chunk ids (`<file>::<n>`) and metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity and text.
**Embedding model used: Chroma's `ONNXMiniLM_L6_V2`**, which runs the same all-MiniLM-L6-v2 model without PyTorch.
I did not use PyTorch (`SentenceTransformerEmbeddingFunction`) to keep the environment small on an old laptop (Intel Core i3-2370M); every reference number below was reproduced with the ONNX version.

**(c) Retrieval on the 16 questions of `policy_eval.csv`** (12 answerable, 4 unanswerable; top-1 file and similarity):

| # | Question (shortened) | Top-1 file | Similarity | Correct file? |
|---|---|---|---|---|
| 0 | Top-up deducted, recharge failed: refund time? | recharge_and_refund | 0.637 | yes |
| 1 | Paid cash at a shop, money returned? | recharge_and_refund | 0.575 | yes |
| 2 | Topped up the wrong customer ID | recharge_and_refund | 0.439 | yes |
| 3 | Automatic payment does not go through | recharge_and_refund | 0.453 | yes |
| 4 | Switch to a cheaper pack right away? | plan_change | 0.492 | yes |
| 5 | How many extra channel packs at once? | plan_change | 0.407 | yes |
| 6 | Cost of an HD-capable box on a Standard plan | plan_change | 0.617 | yes |
| 7 | Discount for a long-term subscriber likely to leave | retention_offers | 0.612 | yes |
| 8 | Two offers back to back? | retention_offers | 0.482 | yes |
| 9 | Picture keeps breaking up and freezing | technical_support | 0.334 | yes |
| 10 | Engineer visit for a Premium customer | technical_support | 0.540 | yes |
| 11 | Fee for not returning the set top box | cancellation | 0.576 | yes |
| 12 | Who won the cricket world cup final? (unanswerable) | recharge_and_refund | 0.069 | - |
| 13 | Recipe for paneer butter masala (unanswerable) | plan_change | -0.047 | - |
| 14 | Student discount? (unanswerable) | retention_offers | 0.295 | - |
| 15 | International roaming on the mobile app? (unanswerable) | plan_change | 0.304 | - |

| Result | Value |
|---|---|
| Answerable questions with the correct file in the top 3 | **12 of 12** |
| Answerable questions with the correct file at top 1 | **12 of 12** |
| Top-1 similarity, answerable questions | **0.334 to 0.637** (mean 0.514) |
| Top-1 similarity, the 4 unanswerable questions | **0.069, -0.047, 0.295, 0.304** |
| Keyword baseline (lower-case words minus `mock_llm.STOP`, most shared words, ties to the alphabetically first file), top-1 correct | **9 of 12** |

**Why meaning-based search beats keyword matching.** The keyword baseline fails when a question is worded differently from the policy or shares only accidental words:
"top-up money ... recharge did not go through" and "automatic payment does not go through" both lean on the word "through", which sits in the cancellation policy, and "switch to a cheaper pack" shares no word with the plan-change policy (which says "downgrade") but does share "pack" with another file.
Embeddings compare meaning, so "cheaper pack" lands near "downgrade" and "money returned" near "refund", which is why all 12 answerable questions were routed correctly.

**Closest unanswerable question.** "Is international roaming available on the mobile app?" (similarity 0.304, just 0.030 below the lowest answerable question) comes closest to being mistaken for an answerable one:
it is a short customer question about the availability of a service feature, which looks like the plan and add-on questions, so it lands in `plan_change_policy.txt` even though no policy mentions roaming or an app.
"Does the company offer a student discount?" (0.295) is nearly as close because the retention policy talks about discounts: the embedding captures the topic, not whether the answer exists.

**(d) Calibrate and ground.** Threshold = midpoint of the lowest answerable top-1 similarity (0.334) and the highest unanswerable one (0.304) = **0.32**.
**Honest margin:** the window between the two ranges is only 0.030 wide, so the threshold sits just 0.014 below the lowest answerable question (question 9, the freezing picture)
and 0.016 above the highest unanswerable one (roaming). A different embedding build or a slightly different wording could move a borderline question across the line;
no result flipped in my run, and the threshold was set on the same 16 questions that it is evaluated on, so it has not been tested on unseen questions.

`answer(question)`: if the best similarity is below the threshold it returns exactly `I don't have enough information to answer that.` **without calling the model**;
otherwise it sends a system message starting with `POLICY ASSISTANT` (answer using only the context, otherwise say you do not have enough information) and a user message
`CONTEXT:`, the three chunks each preceded by `[<file name>]` and separated by blank lines, then `QUESTION:` and the question. It returns the answer and the sources.
The ungrounded prompt is the system message `POLICY ASSISTANT. Answer the question.` with no threshold and no context. `outputs/rag_eval.csv` has the columns
`question`, `expected_file`, `top1_source`, `top1_similarity`, `hit_at_3`, `grounded_answer`, `ungrounded_answer` (16 rows).

| | Result |
|---|---|
| Grounded answers that contain the expected fact | **12 of 12** |
| Unanswerable questions that received the fallback sentence | **4 of 4** |
| Ungrounded prompt | The **same confident invented answer for all 16 questions**: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

The invented answer is wrong for the policy questions (for example the refund policy says 5 working days) and invents a fee even for questions that have nothing to do with fees,
which is exactly the failure that grounding and the threshold prevent.

**(e) Chunk size matters** (12 answerable questions):

| Chunking | Chunks | Expected fact among the top-3 chunks | Grounded answers containing the fact |
|---|---|---|---|
| size 400, overlap 60 | 13 | 12 of 12 | 12 of 12 |
| size 200, overlap 30 | 25 | 11 of 12 | 8 of 12 |

Smaller chunks lost information because policy sentences are often longer than 200 characters, so a sentence and its number or condition get cut across two chunks and one half can be missing from the top 3.
In addition, three 200-character chunks give the model only about 600 characters of context instead of about 1,200, so the answer is more likely to be a fragment without the key fact (8 of 12 instead of 12 of 12).

### D5. The Retention Copilot (`copilot.py`)

`build_brief(subscriber_id)` returns the facts, a validated brief and a status. Steps:

1. **Facts with SQL.** `tenure_months` and the number of failed recharges in the 6-month window ending 2026-03-31 are read from `data/tataplay.db` with SQL
   (`COALESCE(SUM(CASE ...), 0)`, so an empty sum counts as 0, as in Part B). The subscriber's row and recharge rows are also read, and the **same function as in Part B** (`build_features` in `features.py`)
   builds the full feature row. The code asserts that the SQL count equals `n_failed_6m` from `features.py`. A missing `payment_mode` arrives from SQLite as `None` and is converted to `NaN` before scoring.
2. **Probability and re-scoring.** `churn_probability` is read from `outputs/test_scores.csv`, the subscriber is re-scored with `outputs/churn_model.joblib`,
   and the code asserts that the two agree to 4 decimals (`abs(difference) < 0.00005`); the assertion held for all 15 subscribers.
3. **Risk band** from the probability: **High** if it is at least 0.40, **Medium** if at least 0.20, otherwise **Low**.
4. **Segment** from `outputs/segments.csv`.
5. **Retrieval:** the top-3 chunks (the D4 retriever) for the query `retention offer for a <band> risk subscriber with <tenure> months tenure and <failed> failed recharges`.
6. **Brief:** a system message starting with `RETENTION BRIEF` and a user message with `FACTS:` (subscriber_id, risk_band, tenure_months, failed_recharges_6m, segment), a blank line, and `POLICY CONTEXT:` with the chunks each preceded by `[<file name>]`.
   The reply is parsed with `PydanticOutputParser(RetentionBrief)` (`subscriber_id`, `risk_band` in High / Medium / Low, `recommended_action`, `policy_source`).
   Own consistency checks reject a brief whose `subscriber_id` or `risk_band` differs from the facts sent or whose `policy_source` is not a real policy file.
   A failure is retried up to 2 times with a `VALIDATION ERROR:` message, as in D3; a brief that still fails is returned as `manual_review` instead of crashing.

**Retention rule (from `retention_offers_policy.txt`):** an offer is made only to High-risk subscribers. High with 3 or more failed recharges: auto-renew setup call and 7-day grace extension;
otherwise High with 12 or more months of tenure: loyalty discount of 15 percent on the next three recharges; otherwise High: free add-on pack for 2 months. Medium and Low: no retention offer.

**Run over the 15 subscribers of `outputs/retention_priority.csv`** (`outputs/retention_briefs.jsonl`, one line per subscriber):

| Subscriber | Churn probability | Band | Tenure (months) | Failed recharges (6 months) | Recommended action |
|---|---|---|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Offer an auto-renew setup call and a 7 day grace extension. |
| TP02346 | 0.7270 | High | 52 | 4 | Offer an auto-renew setup call and a 7 day grace extension. |
| TP02228 | 0.5828 | High | 22 | 1 | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP00923 | 0.5319 | High | 46 | 1 | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP00986 | 0.7046 | High | 0 | 0 | Offer a free add-on pack for 2 months. |
| TP00453 | 0.5758 | High | 6 | 1 | Offer a free add-on pack for 2 months. |
| TP00061 | 0.6887 | High | 0 | 0 | Offer a free add-on pack for 2 months. |
| TP01620 | 0.6533 | High | 5 | 1 | Offer a free add-on pack for 2 months. |
| TP00188 | 0.6572 | High | 38 | 3 | Offer an auto-renew setup call and a 7 day grace extension. |
| TP02317 | 0.4429 | High | 34 | 2 | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP01548 | 0.3662 | Medium | 34 | 2 | No retention offer applies; keep monitoring the account. |
| TP01015 | 0.4021 | High | 16 | 2 | Offer a loyalty discount of 15 percent on the next three recharges. |
| TP00834 | 0.6513 | High | 10 | 2 | Offer a free add-on pack for 2 months. |
| TP00447 | 0.4435 | High | 1 | 0 | Offer a free add-on pack for 2 months. |
| TP02113 | 0.7454 | High | 50 | 3 | Offer an auto-renew setup call and a 7 day grace extension. |

| Result | Value |
|---|---|
| Valid and consistent briefs | **15 of 15** (none needed `manual_review`) |
| Risk bands | **14 High, 1 Medium** |
| Recommended actions | 4 setup call and grace extension, 4 loyalty discount, 6 free add-on pack, 1 no offer |
| Briefs that follow the offer rule | **15 of 15** |
| Briefs whose `policy_source` is `retention_offers_policy.txt` | **15 of 15** |
| Rate-limited responses recovered | 1 |

The reference design (13 High, 2 Medium) puts TP01015 just under the 0.40 line; with my saved model its probability is **0.4021**, so it is High, which changes the counts to 14 / 1.
This shows how sensitive the band is to the cut-off and to the exact model build: a probability this close to the line could fall on either side.
Every brief carries the policy file that states the rule, so each recommendation can be traced to a document.

## Limitations and Next Steps

**Limitations**

1. **Synthetic data.** All data is generated by a script and is not real, so the scores and the reference numbers show that the method works, not how it would perform on real subscribers. The tickets and policies are fictional too.
2. **One time window and one churn month.** Features are computed as of 2026-03-31 and the target is one month (April 2026). There is no seasonality, no repeated windows and no time-based validation, so stability over time is unknown.
3. **A deterministic mock language model.** The classifier, extraction and brief results come from the scripted behaviour of `mock_llm.py` (for example, exactly 4 ticket errors and 12 chatty replies), not from a real model. A real model would fail in different ways, and the optional live mode was never tested against a real endpoint.
4. **The priority list uses test-set subscribers whose outcome is already known.** 12 of the 15 listed subscribers really churned, which illustrates the method but is not a forward-looking evaluation. The Ridge spend model was also fitted on a split of its own, so some of these subscribers' next-cycle recharge values were seen when it was trained.
5. **A thin retrieval margin.** The similarity of the weakest answerable question (0.334) and of the strongest unanswerable one (0.304) differ by only 0.030, the 0.32 threshold sits 0.014 and 0.016 from them, and it was tuned on the same 16 questions it is evaluated on, so a different embedding build or new questions could cross the line.
6. **Small validation and test sets and a flat cost curve.** The validation and test sets have 480 subscribers (103 churners each). The cost curves are nearly flat near their minimum, and the model that cost less on validation (the random forest) cost more on the test set than logistic regression, so the choice between them is not statistically clear.
7. **Fixed, uncalibrated cut-offs.** The risk bands (0.40 and 0.20), the INR 1,200 and INR 300 costs and the retention rules are given by the brief, and the forest's probabilities are not calibrated. TP01015, at 0.4021, shows how a tiny change in the model could move a subscriber to another band and another offer.
8. **Embedding model.** The ONNX version of the embedding model was used instead of the PyTorch one; the brief says it is the same model, and every reference number was reproduced, but I did not compare the two.

**Next steps.** Validate on a later time window; calibrate the probabilities and choose the risk cut-offs from cost; test the pipelines against a real hosted model through the live switch and keep the `manual_review` queue monitored;
build a larger retrieval evaluation set (and try hybrid keyword plus embedding search) before trusting a similarity threshold; and fill the retention offers from a measured uplift instead of a fixed rule.

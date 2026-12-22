> The full technical write-up. It was the README until 2026-12-14 and moved here so the README can stay short. Nothing was removed.

# Hotel Cancellation Risk Decision System

[![Code, tests and evidence](https://github.com/dbechrakis/hotel-booking-cancellation-ml/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/hotel-booking-cancellation-ml/actions/workflows/evidence.yml)

An end-to-end machine-learning decision product that ranks hotel booking cancellation risk, explains individual scores, and translates calibrated probabilities into transparent intervention-policy scenarios.

**Result:** On 16,835 later bookings, the review threshold flags 45% of bookings and catches 66% of cancellations at 43% precision. Calibrated probabilities have an expected calibration error of 0.025. The deployed model leaves out `country`, which probably carries the outcome (see [Why country was removed](#why-country-was-removed)).

**Stack:** Python · pandas · scikit-learn · SHAP · FastAPI · MLflow · Docker · Azure Container Apps · Streamlit

**Live API:** [hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/docs](https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/docs) (FastAPI on Azure Container Apps, scales to zero, so the first call after an idle spell is slower)

**[Try it in your browser](https://dbechrakis.github.io/hotel-booking-cancellation-ml/)** · [Full app](https://dbechrakis-hotel-cancellation.streamlit.app/) · [Scoring API](#scoring-api) · [Experiment tracking](docs/experiment-tracking.md) · [Calibration](docs/calibration.md) · [Inspect the holdout evidence](VALIDATION.md) · [Read the design choices](docs/architecture.md#design-decisions)

## Decision in 60 seconds

| Question | Evidence | Decision supported | Boundary |
|---|---|---|---|
| Which bookings merit a limited retention review? | A logistic model ranks **23,989 later bookings** with **0.622 average precision** (base rate 0.315). A review threshold set for 80% recall on early post-cutoff bookings caught **66% of cancellations at 43% precision** on the 16,835 later ones. Isotonic calibration brings probability calibration error to **0.025**. | Explore a review threshold and contact capacity using the holdout simulator. Prioritize a booking only when its risk clears the threshold **and** assumed expected value is positive. | The intervention success rate and recoverable margin are assumptions. No retention uplift or production outcome has been measured. |

[Read the business analysis case: user need, requirements and acceptance scenarios](docs/business-analysis-case.md).

[See how the assumed uplift would be measured: A/B design and sample sizes](docs/experiment-design.md).

![Live Hotel app scoring a sample booking and showing model contributions](docs/live-app-scoring.jpg)

The live app scores a booking and simulates contact policies against a saved later-period holdout. The screenshot shows one example with the default assumptions. The displayed economic value is a scenario, not measured intervention uplift. The screenshot was retaken on 2026-12-14 with the deployed model, which does not use `country`.

## Business problem

Hotels cannot contact every booking with the same retention effort. A useful system must answer more than “will this booking cancel?” It must connect risk ranking to an operating decision:

- Which bookings should be reviewed first?
- How does the contact threshold change workload, precision, and cancellation recall?
- Under explicit assumptions about intervention cost and effectiveness, which policy has positive expected value?
- Which booking attributes pushed an individual score higher or lower?

This repository separates those questions. The model estimates historical cancellation risk. The decision layer applies user-controlled economics. It does **not** claim that contacting a guest causally prevents cancellation.

## Product flow

```mermaid
flowchart TD
    A["Booking attributes"] --> B["Feature validation"]
    B --> C["Cancellation probability"]
    C --> D["Risk band + contributions"]
    C --> E["Policy threshold"]
    E --> F["Intervention scenario"]
```

The Streamlit application has three connected views:

1. **Score a booking.** Probability, risk band, assumed intervention value, recommendation, and largest logistic contributions.
2. **Threshold simulator.** Workload, precision, recall, missed cancellations, and assumed net value across thresholds on the later-period holdout.
3. **Model evidence.** Validation design, row counts, metrics, and explicit limitations.

## Validated model evidence

The analysis uses all 119,390 rows from the public Hotel Booking Demand snapshot and an inferred booking-date split. Training observations must precede the cutoff and have both their scheduled stay and outcome resolved before it. Later bookings form the holdout.

| Model | F1 | Precision | Recall | Average precision | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Prior baseline | 0.0000 | 0.0000 | 0.0000 | 0.3152 | 0.5000 |
| Logistic Regression | 0.5435 | 0.5788 | 0.5122 | 0.6457 | 0.7753 |
| **Random Forest** | **0.5685** | **0.6061** | **0.5354** | **0.6797** | **0.8080** |

These are the notebook's threshold-free ranking scores plus a fixed 0.50 comparison point. **They were run with `country` as an input, which the deployed model no longer uses** (see [Why country was removed](#why-country-was-removed)). The deployed review threshold is chosen separately (below). Random Forest ranks the holdout better. The deployed artifact uses Logistic Regression because it is compact and directly explainable through signed contributions. The training script first reproduces the Logistic Regression row above with `country`, then fits the deployed model without it: average precision 0.6224 and ROC AUC 0.7432.

`arrival_date_year` is not a model input. As a numeric feature it pushed every later booking beyond the training years, which inflated scores by about 14 points. Removing it slightly improved ranking (AP 0.644 → 0.646). It also brought the raw-score Brier score from 0.229 to 0.182, and turned the retrospective lead-time regression from R² −1.83 into +0.06 (Ridge).

Which inputs carry the ranking was checked once by refitting the deployed Logistic Regression on the same chronological split with one input removed. This check is not part of CI.

| Input removed | ROC-AUC | Average precision |
|---|---:|---:|
| None | 0.7753 | 0.6457 |
| `deposit_type` | 0.7710 | 0.6093 |
| `country` | 0.7432 | 0.6224 |
| `lead_time` | 0.7645 | 0.6336 |

### Why country was removed

`country` matters most for ranking, which needs a caution. In this dataset the guest's country is often only confirmed at check-in, so a booking that cancels can keep the hotel's default country (Portugal). Portuguese bookings cancel at 56.6% against 23.6% for the rest, and they are 62% of all cancellations. That pattern fits leakage of the outcome into `country`, though domestic guests may also simply cancel more, and the data cannot separate the two. A booking made today does not have the checked-in country, so a model that leans on it would score worse in service than on this file. The deployed model therefore **leaves `country` out**. The API no longer accepts the field and rejects a request that carries it.

What that costs, on the same split and the same rules for the calibrator and the threshold ([`scripts/country_check.py`](scripts/country_check.py), [`outputs/country_check.json`](outputs/country_check.json)):

| | With `country` | Without `country` (deployed) |
|---|---:|---:|
| ROC-AUC, 23,989 later bookings | 0.7753 | 0.7432 |
| Average precision | 0.6457 | 0.6224 |
| Calibration error after isotonic (ECE), 16,835 bookings | 0.013 | 0.025 |
| Brier score after isotonic | 0.174 | 0.184 |
| Recall at the 80%-recall threshold, 16,835 bookings | 69.6% | 66.3% |
| Precision at that threshold | 45.3% | 42.9% |

The loss is real and modest, and the lower figures are the ones this page reports. `deposit_type` costs little AUC, but it costs 0.036 of average precision because non-refundable bookings cancel almost always (99.2% in training). That is a known property of this dataset and the reason the score distribution shifts after the threshold window, as described under [Monitoring](#monitoring).

### Tracked model comparison

[`scripts/track_experiments.py`](scripts/track_experiments.py) reruns the comparison under MLflow with a gradient-boosting candidate added. It keeps the notebook's inputs, including `country`, so it stays comparable with the notebook table, and it is recorded history of how the model was chosen, not the deployed model's scores. It selects on an inner chronological validation window inside the training period, then scores every candidate once on the holdout. It also records calibration (Brier score) and registers the deployed pipeline as `hotel-cancellation-risk@production`.

| Model | Validation AP (selects) | Holdout AP | Holdout Brier |
|---|---:|---:|---:|
| Logistic Regression (notebook inputs, raw score) | 0.471 | 0.646 | 0.175 |
| Random Forest (selected) | **0.502** | 0.680 | 0.163 |
| Hist Gradient Boosting | 0.449 | **0.690** | **0.161** |

Validation and holdout disagree on the best tree model, so the holdout winner is not presented as the selected model. Gradient boosting has the weakest validation score but the best holdout score. That is exactly the case where choosing on the holdout would overstate performance. [Protocol and full results](docs/experiment-tracking.md).

### Calibrated probabilities and the review threshold

The class-weighted score averages 41% on later bookings while 29% cancel. Expected intervention value multiplies a probability by money, so it needs calibration. The system serves the raw **risk score** for ranking and the review threshold, and an **isotonic-calibrated probability** for risk bands and economics. The calibrator and the threshold were chosen on the earliest 30% of later bookings and evaluated on the other 16,835:

| | Brier | ECE | Mean predicted vs observed |
|---|---:|---:|---:|
| Raw risk score | 0.199 | 0.119 | 41.1% vs 29.2% |
| **Isotonic probability** | **0.184** | **0.025** | **27.9% vs 29.2%** |

The threshold rule is "catch 80% of cancellations". It produced a risk-score cut of 0.469. On the later bookings that cut flagged 45% of bookings and caught **66%** of cancellations at **43%** precision, short of the 80% target. The cancellation rate fell from 37% to 29% between the two windows, so a fixed threshold drifts and needs monitoring (see [Monitoring](#monitoring)). [Protocol, reliability diagram and history](docs/calibration.md).

[Classification metrics](outputs/classification_metrics.csv) · [Compressed holdout scores and probabilities](outputs/holdout_predictions.csv.gz) · [Split manifest](outputs/validation.json)

## Validation design

- **Train:** 79,590 matured bookings.
- **Test:** 23,989 later bookings.
- **Purged:** 15,811 bookings that did not satisfy the matured-training or later-test contract.
- **Cutoff:** 2017-01-12.
- Imputation, scaling, and encoding are fitted on training data only.
- Final reservation status, assigned room, booking changes, waiting-list duration, and mutable request/parking counts are excluded.
- The 0.50 comparison threshold is fixed. The deployed review threshold is chosen on the first 30% of later bookings only.
- The source file and exported model are protected by SHA-256 fingerprints.

The design reduces obvious temporal and outcome leakage. It does not prove stability across future seasons, new hotels, or changed operating policies.

### Rolling backtest

The single split above is one draw. [`scripts/rolling_backtest.py`](scripts/rolling_backtest.py) scores the deployed pipeline at four cutoffs three months apart, each trained on matured bookings before it and tested on the bookings made in the next six months. As in the deployed system, the earliest 30% of the test window sets the calibrator and the 80%-recall threshold, and the other 70% evaluates. The design was written in [`VALIDATION.md`](VALIDATION.md) before the run.

| Cutoff | Training rows | Test bookings | Average precision | ROC-AUC | ECE | Flagged | Recall at threshold | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2016-04-12 | 34,225 | 23,412 | 0.571 | 0.670 | 0.050 | 56% | 70.6% | 44.5% |
| 2016-07-12 | 50,138 | 28,015 | 0.709 | 0.755 | 0.060 | 72% | 90.3% | 47.4% |
| 2016-10-12 | 65,742 | 31,627 | 0.735 | 0.788 | 0.046 | 63% | 85.5% | 48.5% |
| 2017-01-12 | 79,590 | 22,509 | 0.634 | 0.747 | 0.026 | 44% | 66.0% | 45.0% |

- **Ranking moves a lot.** Average precision runs 0.571 to 0.735 and ROC-AUC 0.670 to 0.788 across the four cutoffs. The single-split values (0.622 and 0.743) sit inside both ranges.
- **The recall target is met in some cutoffs and missed in others.** Recall at the 80%-recall threshold runs 66.0% to 90.3%. It is above 80% at two of the four cutoffs and below at two, and the 2017-01-12 cutoff, which this page reported as the shortfall, is the lowest. So the shortfall is a feature of the last window and not a constant property of the rule. A fixed threshold still needs monitoring.
- **Calibration error is small throughout.** ECE runs 0.026 to 0.060 and the single-split 0.025 sits at its lower edge. The 2017-01-12 row differs slightly from the single split above because its test window is the six months from the cutoff and not every later booking.
- Four cutoffs are not four independent draws. Their training windows nest and the test windows of the three earlier ones overlap. Results: [`outputs/rolling_backtest.csv`](outputs/rolling_backtest.csv).

## Decision economics

For one booking, the application calculates:

```text
Expected intervention value
= calibrated cancellation probability × assumed intervention success × recoverable margin
− intervention cost
```

A booking is prioritized when its **risk score** clears the policy threshold and this expected value is positive.

For the holdout policy simulator:

```text
Assumed net value
= identified cancellations × assumed intervention success × recoverable margin
− contacted bookings × intervention cost
```

These formulas are scenarios, not realised uplift. The dataset contains no randomized retention intervention, so success rate and recoverable margin must be supplied as assumptions.

## From a probability to a room limit

Capacity is inferred, since the file has none: it is the highest occupancy seen before 2017-01-12, 226 rooms for the City Hotel and 187 for the Resort Hotel. The value of any room limit below is scenario arithmetic under an assumed demand share, not a measured outcome. The question is how many rooms a hotel could sell above capacity for a night, given the bookings on hand at 30, 14, 7 or 3 days before it. It was answered on 139 nights per hotel from 2017-04-15 to 2017-08-31, with every method learning only from nights already past.

**The booking-level model did not beat a flat rate.** The deployed probability is made at booking time and is badly wrong for bookings that are still alive days before arrival. Used as it is (`at_booking`) it predicts about 70 too few arriving guests per night for the City Hotel at 7 days. Recalibrated per horizon (`model`) it is still worse than one flat failure rate per hotel (`flat`) and than three segment rates (`segment`). The exact count distribution is far too narrow, so a `model_od` variant widens it, and then overshoots.

| Method | Score at 30 days | at 14 | at 7 | at 3 | 80% coverage at 30 days | at 14 | at 7 | at 3 |
|---|---|---|---|---|---|---|---|---|
| `flat` | 7.35 | 5.39 | 3.79 | 2.73 | 34.9% | 36.0% | 37.8% | 45.3% |
| `segment` | 6.10 | 4.58 | 3.13 | 2.16 | 43.5% | 45.7% | 50.0% | 56.8% |
| `at_booking` | 38.09 | 45.90 | 51.08 | 53.45 | 1.1% | 0.0% | 0.0% | 0.0% |
| `model` | 9.23 | 6.04 | 4.23 | 2.74 | 21.2% | 30.6% | 32.7% | 41.7% |
| `model_od` | 7.63 | 5.17 | 3.68 | 2.51 | 95.3% | 88.1% | 93.5% | 96.4% |

The score is the continuous ranked probability score in rooms, so lower is better. Coverage is the share of nights on which the count of arriving guests fell inside the method's central 80% interval. Both hotels are pooled.

**Net value of the rule, per 100 hotel nights, at a cost ratio of 2.** A walked guest costs twice a room night. The three columns are the share of the extra rooms assumed to be booked on constrained nights. *Scenario arithmetic under an assumed demand share, not a measured outcome.*

| Method | Horizon | Share 0.25 | Share 0.5 | Share 1 |
|---|---|---|---|---|
| `flat` | 30 days | 5.3 | 8.4 | 4.1 |
| `segment` | 30 days | 3.0 | 5.0 | 5.2 |
| `at_booking` | 30 days | -5.5 | -320.9 | -1225.4 |
| `model` | 30 days | 11.0 | 16.0 | 0.6 |
| `model_od` | 30 days | 4.7 | 8.3 | 10.6 |
| `flat` | 7 days | 66.2 | 117.5 | 117.6 |
| `segment` | 7 days | 55.5 | 99.6 | 118.4 |
| `at_booking` | 7 days | 2.0 | -942.8 | -3185.3 |
| `model` | 7 days | 74.7 | 133.4 | 115.3 |
| `model_od` | 7 days | 63.7 | 115.0 | 126.2 |

Selling on `at_booking` loses room nights at every share above 0.25, because it sells far too many. The other methods gain in this scenario. With capacity 5 rooms lower, equal to or 5 rooms higher, the net value at 30 days, a share of 0.5 and a cost ratio of 2 is: flat -3.4 / 8.4 / 21.8, segment 1.4 / 5.0 / 14.1, model -10.8 / 16.0 / 38.2, model_od 0.4 / 8.3 / 20.2, in room nights per 100 hotel nights. See [docs/overbooking-method.md](docs/overbooking-method.md) for the rule and its limits and [VALIDATION.md](VALIDATION.md#overbooking-study-result-2026-11-15) for every expectation.

## Repository structure

```text
hotel-booking-cancellation-ml/
├── app/
│   └── streamlit_app.py              # Risk + policy application
├── artifacts/
│   ├── cancellation_logistic.joblib  # Compact validated pipeline (risk score)
│   ├── cancellation_calibrator.joblib # Isotonic calibrator (probability)
│   └── model_metadata.json           # Contract, metrics, defaults, hashes
├── src/hotel_cancellation/
│   ├── contracts.py                  # Explicit 20-feature contract
│   ├── data.py                       # Matured chronological split
│   ├── model.py                      # Training/inference/explanations
│   ├── calibration.py                # Reliability, ECE, Brier diagnostics
│   ├── monitoring.py                 # PSI drift monitor for live scores
│   ├── decision.py                   # Risk bands, economics, experiment sizing
│   ├── overbooking_view.py           # Read-only view of the room-limit results
│   ├── ledger.py                     # Room ledger: on hand, pickup, occupancy, capacity
│   ├── overbooking.py                # Count forecasts and the room-limit rule
│   └── api.py                        # FastAPI scoring service
├── notebooks/                        # Executed modelling study
├── scripts/
│   ├── download_data.py              # Fingerprinted public source
│   ├── train_decision_artifacts.py   # Reproducible export
│   ├── track_experiments.py          # MLflow comparison + model registry
│   ├── monitoring_replay.py          # Weekly drift replay with hindsight outcomes
│   ├── truncation_check.py           # How much of that drift is the dataset ending
│   ├── overbooking_counts.py         # Capacity, gate counts and constrained nights
│   └── overbooking_backtest.py       # Overbooking study (make overbooking)
├── tests/                             # Decision, artifact and API tests
├── outputs/                           # Metrics, figures, holdout evidence
├── docs/                              # Architecture + archived reports
├── Dockerfile                         # Serving image for the API
├── pyproject.toml
├── requirements.txt                   # Research + app environment
├── requirements-api.txt               # Lean serving environment
└── requirements-dev.txt               # API, MLflow and lint tooling
```

## Run locally

Tested with Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

The committed model artifact and holdout predictions are enough to run the application.

The artifact is a pickled scikit-learn pipeline, so it loads only under the exact
version that exported it (**scikit-learn 1.8.0**, recorded in
[`model_metadata.json`](artifacts/model_metadata.json)). Install the pinned
requirements above. With another version the app stops with an explicit message,
and you can rebuild the artifact for your environment with the training commands below.

For Streamlit Community Cloud, select this repository's `main` branch, set the
entrypoint to `app/streamlit_app.py`, and choose Python 3.12 in advanced settings.
The app-specific [`app/requirements.txt`](app/requirements.txt) installs only
the runtime dependencies. The root requirements file remains for reproducing
the full modelling study. The application uses the committed artifact and
historical holdout, so deployment does not download or retrain source data.

To reproduce training from the fingerprinted source:

```bash
python scripts/download_data.py
python scripts/train_decision_artifacts.py
python -m unittest discover -s tests -v
```

The export script refuses to continue if the source fingerprint does not match or the reproduced Logistic Regression metrics differ from the committed notebook evidence by more than 1e-6. The logistic fit converges to `tol=1e-8`, so refits agree across BLAS builds and thread counts.

## Scoring API

The same hash-verified artifact is served over REST with FastAPI. The service reuses the package's validation, risk bands and decision rules, so an API score and an app score cannot diverge. A test asserts that equality.

**Live:** [https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/docs](https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/docs). It runs on Azure Container Apps with 0.25 vCPU and 0.5 GiB and scales to zero when idle. The first request after an idle spell starts a container and waits for it: 11.7 s in one measurement on 2026-12-09, against 0.24 s once warm. Try it:

```bash
curl -X POST https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/predict -H 'content-type: application/json' -d '{
  "booking": '"$(cat docs/api-example-booking.json)"'
}'
```

Deployment ([`.github/workflows/deploy-azure.yml`](.github/workflows/deploy-azure.yml)): when serving code or the model changes on `main`, the workflow builds the image, tests it on the runner, pushes it to `ghcr.io/dbechrakis/hotel-cancellation-api`, rolls the app to it through OIDC (no stored Azure secret) and runs [`scripts/smoke_test.py`](scripts/smoke_test.py) against the live URL. The job fails unless `/health` reports the committed model hash, the sample booking scores, a booking with `country` gets `422` and `/monitoring` answers. The one-time setup is [`deploy/azure/setup.sh`](deploy/azure/setup.sh). Expected cost is €0: the app stays inside the monthly free grant of Container Apps, there is no paid log workspace, and a 1-unit budget alert watches the subscription.

Run it locally:

```bash
docker build -t hotel-cancellation-api .
docker run -p 8000:8000 hotel-cancellation-api
# Interactive OpenAPI docs: http://localhost:8000/docs
```

Without Docker: `python -m pip install -r requirements.txt -r requirements-dev.txt`, then `make serve`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness plus the served artifact version (first 12 characters of its SHA-256) |
| `GET /model` | Model card: holdout metrics, split, feature contract, category options, limitations |
| `POST /predict` | One booking → risk score, calibrated probability, risk band, flag at the review threshold, top signed contributions. Optional economics → expected value and recommendation |
| `POST /predict/batch` | Up to 1,000 bookings per request |
| `GET /monitoring` | Score drift (PSI) of the last 5,000 scores against the threshold window, flagged share, unseen-category share, latency. The window is kept in process memory, so the image runs one worker and the live app one replica |

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "booking": '"$(cat docs/api-example-booking.json)"',
  "economics": {"recoverable_margin": 200, "intervention_cost": 5, "intervention_success_rate": 0.2}
}'
```

Contract enforcement:

- Unknown fields are rejected with `422`. Sending a post-outcome field such as `reservation_status` cannot silently leak into a score.
- Ranges, months, guests and stay nights are validated before scoring. A day the month does not have (31 February) and a week number that does not fit the date are rejected.
- A categorical value never seen in training is scored, because the encoder ignores it. The response lists it in `unseen_categories` so the caller knows the score used less information.
- Every response carries `model_version` and an `X-Process-Time-Ms` header.
- The threshold and `policy_threshold` apply to `risk_score`; risk bands and expected value use the calibrated `cancellation_probability`.

CI builds the image, starts the container and checks a real prediction on every push. This is a portfolio service: it has no authentication or rate limiting.

## Monitoring

Outcomes arrive only after a booking's stay, so the live service cannot measure recall when it scores. It watches what it is fed instead:

- **Score log.** One JSON line per scored booking: model version, risk score, probability, flag and unseen-category flag. Booking attributes are not logged. Joined with outcomes later, the log gives realised recall.
- **`GET /monitoring`.** Compares a rolling window of the last 5,000 risk scores with the score deciles of the window where the threshold and calibrator were set. It reports the population stability index (PSI, warn at ≥ 0.10 and alert at ≥ 0.25), the flagged share and mean probability against their reference values, the unseen-category share and latency.

[`scripts/monitoring_replay.py`](scripts/monitoring_replay.py) replays the 16,835 later bookings week by week to test whether this would have caught the recall shortfall:

![Weekly monitoring replay](outputs/monitoring/weekly_replay.png)

- **The monitor would have alerted in the third week (2017-02-20) and stayed at warn or alert every week after, months before outcomes confirmed the shortfall.** Realised recall stayed below the 80% target in 27 of 27 weeks. Rolling PSI and weekly recall correlate at −0.23.
- **The cause is visible in the scores.** Non-refundable bookings were 13.1% of the threshold window but 1.4% afterwards. These are near-certain cancellations (risk score of 0.97 or more) that had made 80% recall easy to reach. Once they disappear the top score decile empties, PSI jumps, and the remaining cancellations are harder to catch.
- **Calibration held up better than the threshold.** The weekly mean calibrated probability stayed within 2.7 points of the observed cancellation rate on average. Action on an alert is to re-set the threshold on recent matured outcomes, not to retrain blindly.
- PSI on single weeks is noisy because group bookings arrive in bursts, so the API and the replay use a rolling window.
- **What following the action would have done** ([`scripts/action_replay.py`](scripts/action_replay.py), rule fixed in [`VALIDATION.md`](VALIDATION.md) before the run). When the rolling PSI is at alert for two weeks in a row, re-set the threshold to 80% recall on the latest 2,000 bookings whose stay had ended, at most every four weeks. Over the same 27 weeks this re-set the threshold six times and skipped two (too few matured cancellations). Mean weekly recall rose from **65.4% to 86.7%** and the weeks below 80% fell from 27 to 7. **It did so by flagging far more bookings**: the mean flagged share rose from 44% to 73% and precision fell from 42.0% to 34.4%. Bookings whose stay has ended are short stays, so the pool does not look like the week the threshold then serves, and the first re-set overshoots (recall above 90% for six weeks). A usable rule would need a cap on the flagged share. [Weekly table](outputs/monitoring/action_replay.csv)

[Weekly table](outputs/monitoring/weekly_replay.csv) · [summary](outputs/monitoring/summary.json)

### How much of the drift is the dataset ending

The dataset stops at arrivals on 31 August 2017. A booking made in July 2017 for October 2017 is not in it, so the later the booking week, the shorter the lead times that can appear. [`scripts/truncation_check.py`](scripts/truncation_check.py) cuts the bookings of 2016 at the same day of the year to see what the cut does on its own:

| Booked in | Mean lead time, 2017 | 2016, cut at 31 August | 2016, complete | Lead-time PSI, 2017 | 2016, cut | 2016, complete |
|---|---:|---:|---:|---:|---:|---:|
| January | 85 | 85 | 112 | 0.80 | 0.80 | 0.07 |
| March | 62 | 58 | 106 | 1.52 | 1.58 | 0.11 |
| May | 35 | 34 | 102 | 2.60 | 2.62 | 0.13 |
| July | 18 | 19 | 93 | 4.24 | 4.12 | 0.21 |

- **The lead-time shift is the cut.** The same cut on 2016 gives almost the same PSI, and the complete 2016 shows little shift. It does not mean that guests changed how early they book.
- **Part of the non-refundable drop is the cut too**, because those bookings are made 213 days ahead on average.
- **The weaker ranking is not only the cut.** On the 8,184 later bookings whose lead times are fully visible (booked by 30 April, up to 120 days ahead) ROC-AUC is 0.713, against 0.703 on all later bookings.
- A live service would see every booking on the day it is made, so this kind of drift would not appear there. The replay shows that the monitor reacts to a shift. It does not show how often a real one would happen.

[Result](outputs/monitoring/truncation_check.json)

## Model interpretation and limitations

- Logistic contributions explain the score mechanically. They are not causal effects.
- `country` was removed from the deployed model because it may carry information recorded after booking ([Why country was removed](#why-country-was-removed)). The notebook comparison and the tracked experiments still include it as recorded history. A production version could add it back only if the country known at booking time is available.
- The risk score is a ranking tool, not a guarantee for an individual booking.
- The calibrated probability was fitted on early post-cutoff outcomes and checked on later ones. A shift in the cancellation base rate would require recalibration.
- The threshold simulator reuses one historical holdout for scenario exploration. It is not a second independent validation.
- Intervention effectiveness, guest response, margin recovery, and contact cost are not observed in the dataset.
- Before operational use, the system would require temporal backtesting on newer data, calibration monitoring, fairness/privacy review, and a controlled intervention experiment ([design and sample sizes](docs/experiment-design.md)).

See [VALIDATION.md](VALIDATION.md) and [architecture contracts](docs/architecture.md) for the exact verification boundary.

## Context and authorship

Applied machine-learning portfolio project by **Dimitris Bechrakis**, MSc Data Science at **The American College of Greece**. The historical office documents and older `figures/` directory are retained as archived project material. The notebook, artifacts, tests, and `outputs/` are the current evidence.

Business Analyst · Commercial Analytics & Experimentation · Applied Data Science

## Licensing

The application, package, scripts and tests are MIT-licensed. Data-derived artifacts and archived coursework are excluded. See [LICENSING.md](LICENSING.md) for the exact scope.

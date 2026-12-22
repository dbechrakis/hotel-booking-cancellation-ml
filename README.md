# Hotel Cancellation Risk Decision System

[![Code, tests and evidence](https://github.com/dbechrakis/hotel-booking-cancellation-ml/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/hotel-booking-cancellation-ml/actions/workflows/evidence.yml)

**Which bookings should a hotel contact before they cancel?** A calibrated cancellation model, served as a live API, with a simulator that turns risk scores into a contact plan a team can actually staff.

**[Try it in your browser](https://dbechrakis.github.io/hotel-booking-cancellation-ml/)** · [Full app](https://dbechrakis-hotel-cancellation.streamlit.app/) · [Live API](https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/docs) · [Business analysis case](docs/business-analysis-case.md) · [Validation](VALIDATION.md)

[![The demo page: a booking form, a 37% chance of cancelling, and 7 of 20 doors lit](site/preview.png)](https://dbechrakis.github.io/hotel-booking-cancellation-ml/)

The page runs the deployed model in the browser, so it never sleeps. A test holds it to the same scores as the Python package. The full app adds the model evidence and the room-limit study. It is on free hosting, so it may show a wake-up button and need about a minute.

## Results

Tested on **23,989 later bookings** the model never saw, split by booking date so nothing from the future leaks into training.

- **Ranks risk well above chance.** Average precision 0.622 against a 0.315 base rate.
- **Turns a score into a workload.** The review threshold flags 45% of bookings and catches **66% of cancellations at 43% precision**.
- **Probabilities you can multiply by money.** Isotonic calibration cuts calibration error from 0.119 to **0.025**, so expected-value maths in the app is meaningful.
- **Leakage removed, lower score reported.** The guest's country is often only confirmed at check-in, so it probably carries the outcome. It was dropped from the deployed model and the API rejects it.
- **The monitor raises the alarm early, and part of the drift is the dataset ending.** Replayed week by week, it alerted in week three, months before outcomes showed the low recall. But the data stops at arrivals on 31 August 2017, so later booking weeks can only contain short lead times. [How much that explains](DETAILS.md#how-much-of-the-drift-is-the-dataset-ending).

## How it works

```mermaid
flowchart LR
    A["Booking"] --> B["Contract check"]
    B --> C["Risk score"]
    C --> D["Calibrated probability"]
    C --> E["Review threshold"]
    D --> F["Expected value<br/>of a contact"]
    E --> F
```

The full app has four views: score one booking with its main drivers, simulate thresholds against workload and recall, inspect the model evidence, and read the room-limit study. The page has the first two.

## In production

- **FastAPI + Docker** on Azure Container Apps, scaling to zero. Deployed through OIDC with no stored secret ([`deploy-azure.yml`](.github/workflows/deploy-azure.yml)).
- **Every deploy ends with a live smoke test:** model hash, a sample score, rejection of `country` and the monitoring endpoint.
- **MLflow registry** (`hotel-cancellation-risk@production`) and **PSI drift monitoring** at `GET /monitoring`.
- **Cost €0**, inside the free monthly grant, with a budget alert.

```bash
curl -X POST https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/predict \
  -H 'content-type: application/json' -d '{"booking": '"$(cat docs/api-example-booking.json)"'}'
```

The first call after an idle spell starts a container and takes about 12 seconds. Warm calls take a quarter of a second.

## Run it

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
docker build -t hotel-cancellation-api . && docker run -p 8000:8000 hotel-cancellation-api
```

The committed model is enough to run both. Retraining from the fingerprinted source is in [DETAILS.md](DETAILS.md#run-locally).

## Limits

- The value of contacting a guest is an assumption. No retention experiment exists in the data, so the [A/B design](docs/experiment-design.md) to measure it is written but not run.
- One public dataset from two Portuguese hotels, 2015 to 2017. Performance varies across time windows (average precision 0.57 to 0.74 in a [rolling backtest](DETAILS.md#rolling-backtest)).
- A portfolio service, with no authentication or rate limiting.

## Go deeper

[Full write-up](DETAILS.md) · [Calibration](docs/calibration.md) · [Experiment tracking](docs/experiment-tracking.md) · [Architecture and design choices](docs/architecture.md) · [Overbooking study](docs/overbooking-method.md)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · MIT for code, see [LICENSING.md](LICENSING.md)

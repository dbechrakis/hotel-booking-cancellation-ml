# Hotel Cancellation Risk

[![Code, tests and evidence](https://github.com/dbechrakis/hotel-booking-cancellation-ml/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/hotel-booking-cancellation-ml/actions/workflows/evidence.yml)

**Which bookings should a hotel call before they cancel?** A model that gives each booking a chance of cancelling, and a simulator that turns those chances into a call list a team can actually staff.

**[Try it in your browser](https://dbechrakis.github.io/hotel-booking-cancellation-ml/)** · [Business analysis case](docs/business-analysis-case.md) · [Live API](https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/docs) · [Full app](https://dbechrakis-hotel-cancellation.streamlit.app/) (may need a minute to wake up)

[![The demo page: a booking form, a 37% chance of cancelling, and 7 of 20 doors lit](site/preview.png)](https://dbechrakis.github.io/hotel-booking-cancellation-ml/)

## Results

Tested on **23,989 later bookings** the model never saw.

- **It finds the risky bookings.** The call list holds 45% of bookings and catches **66% of the cancellations**, and 43% of the guests on it do cancel.
- **Its percentages can be trusted.** Calibration cut the gap between predicted and actual rates from 0.119 to **0.025**, so they can be multiplied by money.
- **It refuses a flattering shortcut.** A guest's country is often confirmed only at check-in, so it probably gives the outcome away. It was removed, and the lower score is the one reported.
- **It notices when the world changes.** Replayed week by week, the monitor raised its alarm in week three, months before the results showed a problem. [Part of that drift](DETAILS.md#how-much-of-the-drift-is-the-dataset-ending) is only the dataset ending.

## How it works

```mermaid
flowchart LR
    A["Booking"] --> B["Checks on<br/>the input"]
    B --> C["Risk score"]
    C --> D["Chance of<br/>cancelling"]
    C --> E["On the call list<br/>or not"]
    D --> F["What a call<br/>is worth"]
    E --> F
```

- **The page** runs the model inside the browser. A test holds it to the same scores as the Python package.
- **The API** runs in a container on Azure at €0, with drift monitoring and an MLflow registry. Every deploy ends with a live test.

```bash
curl -X POST https://hotel-cancellation-api.orangepond-baf85580.germanywestcentral.azurecontainerapps.io/predict \
  -H 'content-type: application/json' -d '{"booking": '"$(cat docs/api-example-booking.json)"'}'
```

## Run it

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

## Limits

- **What a call is worth is an assumption.** Nobody has measured it. The [A/B test](docs/experiment-design.md) that would is designed but not run.
- **Two Portuguese hotels, 2015 to 2017.** Results vary between periods: average precision 0.57 to 0.74 in a [rolling backtest](DETAILS.md#rolling-backtest).
- **A portfolio service**, with no login or rate limit.

**Go deeper:** [Full write-up](DETAILS.md) · [Validation](VALIDATION.md) · [Calibration](docs/calibration.md) · [Overbooking study](docs/overbooking-method.md) · [Architecture](docs/architecture.md) · [Experiment tracking](docs/experiment-tracking.md)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · MIT for code, see [LICENSING.md](LICENSING.md)

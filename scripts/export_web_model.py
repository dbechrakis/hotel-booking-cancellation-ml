"""Write site/model.js, the numbers the static demo needs to score a booking in the browser.

    python scripts/export_web_model.py

The deployed model is a logistic regression with an isotonic calibrator, so its coefficients are enough: no server is
called and nothing has to wake up. tests/test_web_model.py fails when the file is out of date, and checks that
site/score.js gives the same score as the Python package.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hotel_cancellation.contracts import (
    CATEGORICAL_FEATURES,
    MONTHS,
    NUMERIC_FEATURES,
    arrival_weeks,
    days_in_month,
)
from hotel_cancellation.decision import threshold_table
from hotel_cancellation.model import ModelBundle, load_model_bundle

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "site" / "model.js"


def web_model(bundle: ModelBundle, holdout: pd.DataFrame) -> dict:
    prep, model = bundle.pipeline.named_steps["prep"], bundle.pipeline.named_steps["model"]
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    encoder = prep.named_transformers_["cat"].named_steps["encode"]
    coefficients = [float(c) for c in model.coef_[0]]
    split = len(NUMERIC_FEATURES)
    numeric = {
        name: {"mean": float(mean), "scale": float(scale), "coef": coef}
        for name, mean, scale, coef in zip(NUMERIC_FEATURES, scaler.mean_, scaler.scale_, coefficients[:split])
    }
    categorical, position = {}, split
    for name, options in zip(CATEGORICAL_FEATURES, encoder.categories_):
        categorical[name] = dict(zip(map(str, options), coefficients[position:position + len(options)]))
        position += len(options)
    assert position == len(coefficients)
    steps = np.arange(5, 96) / 100
    table = threshold_table(holdout["is_canceled"], holdout["risk_score"], 0, 0, 0, thresholds=steps)
    metadata = bundle.metadata
    return {
        "version": metadata["artifact_sha256"][:12],
        "threshold": metadata["threshold"],
        "intercept": float(model.intercept_[0]),
        "numeric": numeric,
        "categorical": categorical,
        "calibration": {
            "score": [float(x) for x in bundle.calibrator.X_thresholds_],
            "probability": [float(y) for y in bundle.calibrator.y_thresholds_],
        },
        # The week number follows from the date, as in the app: the earliest one the date can have.
        "weeks": {m: [min(arrival_weeks(m, d)) for d in range(1, days_in_month(m) + 1)] for m in MONTHS},
        "holdout": {
            "bookings": len(holdout),
            "cancellations": int(holdout["is_canceled"].sum()),
            "thresholds": [
                [float(t), int(n), int(tp)]
                for t, n, tp in zip(table["threshold"], table["interventions"], table["true_positives"])
            ],
        },
    }


def render() -> str:
    bundle = load_model_bundle(ROOT / "artifacts")
    holdout = pd.read_csv(ROOT / "outputs" / "holdout_predictions.csv.gz")
    # The threshold and the calibrator were fitted on the earliest part of the holdout, so that part is left out.
    holdout = holdout[holdout["calibration_role"] == "evaluation"]
    data = json.dumps(web_model(bundle, holdout), separators=(",", ":"))
    return f"// Written by scripts/export_web_model.py. Do not edit.\nglobalThis.MODEL = {data};\n"


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}, {TARGET.stat().st_size:,} bytes")

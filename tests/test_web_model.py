import json
import os
import random
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import export_web_model  # noqa: E402

from hotel_cancellation.contracts import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURES,
    MONTHS,
    arrival_weeks,
    days_in_month,
)
from hotel_cancellation.decision import (  # noqa: E402
    expected_intervention_value,
    risk_band,
)
from hotel_cancellation.model import (  # noqa: E402
    load_model_bundle,
    local_contributions,
)

NODE = shutil.which("node")
RUN = """
require('./site/model.js'); require('./site/score.js');
const rows = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(rows.map(b => {
  const r = scoreBooking(MODEL, b);
  return {...r, parts: r.parts.slice(0, 6), band: riskBand(r.probability), value: contactValue(r.probability, 100, 5, 0.25)};
})));
"""


def random_bookings(options: dict, count: int) -> list[dict]:
    rng = random.Random(7)
    rows = []
    for _ in range(count):
        row = {name: rng.choice(options[name]) for name in CATEGORICAL_FEATURES}
        row["arrival_date_month"] = month = rng.choice(MONTHS)
        row["arrival_date_day_of_month"] = day = rng.randint(1, days_in_month(month))
        row["arrival_date_week_number"] = min(arrival_weeks(month, day))
        row |= {
            "lead_time": rng.randint(0, 500), "adr": round(rng.uniform(0, 400), 2), "adults": rng.randint(1, 4),
            "children": rng.randint(0, 3), "babies": rng.randint(0, 2), "is_repeated_guest": rng.randint(0, 1),
            "stays_in_weekend_nights": rng.randint(0, 4), "stays_in_week_nights": rng.randint(1, 10),
            "previous_cancellations": rng.randint(0, 5), "previous_bookings_not_canceled": rng.randint(0, 9),
        }
        rows.append(row)
    return rows


class WebModelTests(unittest.TestCase):
    def test_the_committed_file_is_the_current_model(self):
        self.assertEqual((ROOT / "site" / "model.js").read_text(encoding="utf-8"), export_web_model.render(),
                         "run python scripts/export_web_model.py")

    def test_the_figures_written_in_the_page_are_the_recorded_ones(self):
        page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
        metadata = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text())
        validation = json.loads((ROOT / "outputs" / "validation.json").read_text())
        before, after = (metadata["calibration"][f"evaluation_{k}"]["ece"] for k in ("uncalibrated", "calibrated"))
        for text in (
            f"On {metadata['test_rows']:,} bookings",
            f"average precision is {metadata['holdout_metrics']['average_precision']:.3f}",
            f"Guessing gives {validation['test_cancellation_rate']:.3f}",
            f"from {before:.3f} to {after:.3f}",
        ):
            self.assertIn(text, page)

    def test_the_simulator_agrees_with_the_recorded_policy(self):
        policy = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text())["policy"]
        holdout = json.loads(export_web_model.render().split("MODEL = ")[1].rstrip(";\n"))["holdout"]
        _, calls, caught = min(holdout["thresholds"], key=lambda row: abs(row[0] - policy["threshold"]))
        self.assertAlmostEqual(calls / holdout["bookings"], policy["evaluation_flagged_share"], places=2)
        self.assertAlmostEqual(caught / holdout["cancellations"], policy["evaluation_recall"], places=2)
        self.assertAlmostEqual(caught / calls, policy["evaluation_precision"], places=2)

    @unittest.skipUnless(NODE or os.environ.get("CI"), "needs node")
    def test_the_browser_gives_the_same_answer_as_the_package(self):
        bundle = load_model_bundle(ROOT / "artifacts")
        bookings = random_bookings(bundle.metadata["category_options"], 500)
        done = subprocess.run([NODE or "node", "-e", RUN], cwd=ROOT, input=json.dumps(bookings), text=True,
                              capture_output=True, check=True)
        web = json.loads(done.stdout)
        frame = pd.DataFrame(bookings)[FEATURES]
        scores, probabilities = bundle.score(frame)
        np.testing.assert_allclose([w["score"] for w in web], scores, atol=1e-12)
        np.testing.assert_allclose([w["probability"] for w in web], probabilities, atol=1e-9)
        self.assertGreater(len({w["band"] for w in web}), 3)
        for i, w in enumerate(web):
            self.assertEqual(w["band"], risk_band(float(probabilities[i])))
            self.assertAlmostEqual(w["value"], expected_intervention_value(float(probabilities[i]), 100, 5, 0.25))
        for i in range(20):
            expected = local_contributions(bundle.pipeline, frame.iloc[[i]])["contribution"]
            np.testing.assert_allclose([p["contribution"] for p in web[i]["parts"]], expected, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

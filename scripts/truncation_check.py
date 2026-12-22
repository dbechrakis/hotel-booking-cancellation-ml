"""How much of the later drift comes from where the dataset ends.

The data holds arrivals up to 2017-08-31. A booking made in July 2017 for October 2017 is therefore missing, and the later the
booking week, the shorter the lead times that can appear. This script cuts the bookings of 2016 at the same point of the year
(arrivals up to 2016-08-31) and compares: what the cut alone does to 2016 is what it can do to 2017. It also scores the later
bookings whose lead times are fully visible. Needs the raw file. Writes outputs/monitoring/truncation_check.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from hotel_cancellation.monitoring import population_stability_index

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "hotel_bookings.csv"
OUT = ROOT / "outputs" / "monitoring" / "truncation_check.json"
REFERENCE_END = pd.Timestamp("2017-01-12")
VISIBLE_UNTIL = pd.Timestamp("2017-04-30")
VISIBLE_LEAD = 120


def month_rows(frame: pd.DataFrame, reference: pd.Series) -> dict:
    edges = np.unique(np.quantile(reference, np.linspace(0.1, 0.9, 9)))
    bounds = np.concatenate(([-np.inf], edges, [np.inf]))
    shares = np.histogram(reference, bounds)[0] / len(reference)

    def describe(rows: pd.DataFrame) -> dict:
        return {
            "bookings": len(rows),
            "mean_lead_time": round(float(rows["lead_time"].mean()), 1),
            "lead_time_psi": round(float(population_stability_index(shares, rows["lead_time"].to_numpy(), edges)), 2),
            "non_refund_share": round(float((rows["deposit_type"] == "Non Refund").mean()), 4),
        }

    result = {}
    for month in range(1, 9):
        late = frame[(frame["booked"].dt.year == 2017) & (frame["booked"].dt.month == month)]
        full = frame[(frame["booked"].dt.year == 2016) & (frame["booked"].dt.month == month)]
        result[str(month)] = {
            "2017": describe(late),
            "2016_cut_at_31_august": describe(full[full["arrival"] <= "2016-08-31"]),
            "2016_complete": describe(full),
        }
    return result


def main() -> None:
    frame = pd.read_csv(SOURCE)
    frame["arrival"] = pd.to_datetime(
        frame["arrival_date_year"].astype(str) + "-" + frame["arrival_date_month"] + "-" + frame["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d",
    )
    frame["booked"] = frame["arrival"] - pd.to_timedelta(frame["lead_time"], unit="D")
    holdout = pd.read_csv(ROOT / "outputs" / "holdout_predictions.csv.gz", parse_dates=["booking_date"])
    evaluation = holdout[holdout["calibration_role"] == "evaluation"]
    visible = evaluation[(evaluation["booking_date"] <= VISIBLE_UNTIL) & (evaluation["lead_time"] <= VISIBLE_LEAD)]
    result = {
        "last_arrival": str(frame["arrival"].max().date()),
        "by_booking_month": month_rows(frame, frame.loc[frame["booked"] < REFERENCE_END, "lead_time"]),
        "roc_auc_later_bookings": round(float(roc_auc_score(evaluation["is_canceled"], evaluation["risk_score"])), 4),
        "roc_auc_fully_visible": round(float(roc_auc_score(visible["is_canceled"], visible["risk_score"])), 4),
        "fully_visible_bookings": len(visible),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

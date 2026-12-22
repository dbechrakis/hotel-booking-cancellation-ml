"""Stable feature and data contracts for training and inference."""

from calendar import monthrange
from datetime import date

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

FEATURES = [
    "hotel",
    "lead_time",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "adr",
]
TARGET = "is_canceled"

# The deployed contract leaves out `country`. In this dataset the guest's country is often only confirmed at check-in, so a
# cancelled booking can keep the hotel's default country, and the input may carry the outcome (README, "Why country was removed").
# The notebook's comparison and the tracked experiments were run with it and keep using these lists as recorded history.
REMOVED_AFTER_REVIEW = ["country"]
NOTEBOOK_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES[:3] + ["country"] + CATEGORICAL_FEATURES[3:]
NOTEBOOK_FEATURES = FEATURES[:10] + ["country"] + FEATURES[10:]

# arrival_date_year is known before the outcome, but as a numeric input it extrapolates:
# every later booking falls beyond the training years and scores were inflated by about
# 14 points. Seasonality stays in the month, week and day features.
EXCLUDED_EXTRAPOLATING_FIELDS = {"arrival_date_year"}

EXCLUDED_LEAKAGE_FIELDS = {
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "booking_changes",
    "days_in_waiting_list",
    "total_of_special_requests",
    "required_car_parking_spaces",
}

MONTHS = ("January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December")


def days_in_month(month: str) -> int:
    """The last day the month can have. February gives 29, because the booking carries no year."""
    return monthrange(2000, MONTHS.index(month) + 1)[1]


def arrival_weeks(month: str, day: int) -> set[int]:
    """The week numbers this arrival date can have in the source data. Empty if the month has no such day.

    The dataset counts 1 January as week 1 and starts each week on Sunday (all 119,390 rows follow this). The booking
    carries no year, so every calendar year is allowed: one leap year and one common year for each weekday of 1 January.
    """
    weeks = set()
    for year in range(2000, 2028):
        try:
            arrival = date(year, MONTHS.index(month) + 1, day)
        except ValueError:
            continue
        first = date(year, 1, 1)
        days_since_sunday = (first.weekday() + 1) % 7
        weeks.add(((arrival - first).days + days_since_sunday) // 7 + 1)
    return weeks


def arrival_date_problem(month: str, day: int, week: int) -> str | None:
    """Why a month, day and week number cannot belong together, or None when they can.

    One week of slack is allowed, because callers may use another week convention, such as ISO.
    """
    weeks = arrival_weeks(month, day)
    if not weeks:
        return f"{month} has no day {day}"
    low, high = min(weeks), max(weeks)
    if not low - 1 <= week <= high + 1:
        return f"{day} {month} falls in week {low} or {high}, not week {week} (1 January is in week 1, weeks start on Sunday)"
    return None

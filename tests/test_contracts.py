"""The arrival date rules, against how the source data numbers its weeks."""

import unittest
from datetime import date

from hotel_cancellation.contracts import (
    MONTHS,
    arrival_date_problem,
    arrival_weeks,
    days_in_month,
)


class ArrivalDateTests(unittest.TestCase):
    def test_days_a_month_does_not_have(self):
        self.assertEqual(arrival_date_problem("February", 31, 6), "February has no day 31")
        self.assertIsNotNone(arrival_date_problem("April", 31, 18))
        self.assertIsNone(arrival_date_problem("February", 29, 9))

    def test_the_form_offers_exactly_the_days_the_check_accepts(self):
        self.assertEqual([days_in_month(m) for m in MONTHS], [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
        for month in MONTHS:
            for day in range(1, 32):
                self.assertEqual(bool(arrival_weeks(month, day)), day <= days_in_month(month), (month, day))

    def test_week_must_fit_the_date(self):
        self.assertEqual(arrival_weeks("May", 15), {20, 21})
        self.assertIsNone(arrival_date_problem("May", 15, 20))
        self.assertIsNone(arrival_date_problem("May", 15, 19))
        self.assertIn("not week 40", arrival_date_problem("May", 15, 40))

    def test_no_real_date_is_refused(self):
        # 1 January is in week 1 and weeks start on Sunday, as in the source rows: 2015-07-01 is week 27, 2017-08-31 week 35.
        self.assertIn(27, arrival_weeks("July", 1))
        self.assertIn(35, arrival_weeks("August", 31))
        for year in (2015, 2016, 2017, 2024):
            first = date(year, 1, 1)
            for ordinal in range(first.toordinal(), date(year + 1, 1, 1).toordinal()):
                day = date.fromordinal(ordinal)
                week = ((day - first).days + (first.weekday() + 1) % 7) // 7 + 1
                self.assertIsNone(arrival_date_problem(MONTHS[day.month - 1], day.day, week), day)


if __name__ == "__main__":
    unittest.main()

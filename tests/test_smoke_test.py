import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from smoke_test import (  # noqa: E402
    SAMPLE_BOOKING,
    check_contract,
    check_health,
    expected_health,
)

VERSION = expected_health()["model_version"]
BOOKING = json.loads(SAMPLE_BOOKING.read_text(encoding="utf-8"))


class HealthTests(unittest.TestCase):
    def test_expected_version_is_the_committed_artifact_hash(self):
        metadata = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(VERSION, metadata["artifact_sha256"][:12])

    def test_waits_through_a_cold_start_and_an_old_revision(self):
        responses = [OSError("cold start"), {"status": "ok", "model_version": "old"},
                     {"status": "ok", "model_version": VERSION}]
        calls = []

        def fetch(url):
            calls.append(url)
            item = responses[len(calls) - 1]
            if isinstance(item, Exception):
                raise item
            return item

        body = check_health("https://h", expected_health(), fetch=fetch, sleep=lambda _: None, log=lambda _: None)
        self.assertEqual(len(calls), 3)
        self.assertEqual(body["model_version"], VERSION)

    def test_gives_up_when_the_version_never_matches(self):
        with self.assertRaises(RuntimeError):
            check_health("https://h", {"model_version": "x"}, attempts=3, sleep=lambda _: None,
                         fetch=lambda url: {"model_version": "y"}, log=lambda _: None)


class ContractTests(unittest.TestCase):
    def service(self, *, country_status=422, score_version=VERSION, monitoring_version=VERSION):
        def post(url, payload):
            if "country" in payload["booking"]:
                return country_status, {"detail": "extra_forbidden"}
            return 200, {"model_version": score_version, "risk_score": 0.5, "cancellation_probability": 0.4}

        def fetch(url):
            return {"model_version": monitoring_version}

        return {"post": post, "fetch": fetch}

    def test_passes_against_a_service_that_honours_the_contract(self):
        scored = check_contract("https://h", VERSION, BOOKING, **self.service())
        self.assertEqual(scored["model_version"], VERSION)

    def test_fails_when_country_is_accepted(self):
        with self.assertRaisesRegex(RuntimeError, "country"):
            check_contract("https://h", VERSION, BOOKING, **self.service(country_status=200))

    def test_fails_when_a_different_model_scores(self):
        with self.assertRaisesRegex(RuntimeError, "/predict"):
            check_contract("https://h", VERSION, BOOKING, **self.service(score_version="other"))

    def test_fails_when_monitoring_reports_another_model(self):
        with self.assertRaisesRegex(RuntimeError, "/monitoring"):
            check_contract("https://h", VERSION, BOOKING, **self.service(monitoring_version="other"))


if __name__ == "__main__":
    unittest.main()

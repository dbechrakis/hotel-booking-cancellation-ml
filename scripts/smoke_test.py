"""Check that a deployed scoring API serves the committed model and honours its contract.

The deploy workflow (.github/workflows/deploy-azure.yml) runs it against the live URL:

    python scripts/smoke_test.py https://<app>.azurecontainerapps.io

It waits for /health to report the committed artifact version (a scaled-to-zero app needs a
cold start, and an old revision would report an old version), then checks that a sample
booking scores, that a booking with `country` is rejected with 422, and that /monitoring answers.
"""

import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_BOOKING = ROOT / "docs" / "api-example-booking.json"


def fetch_json(url: str) -> dict:
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def post_json(url: str, payload: dict) -> tuple[int, dict]:
    request = Request(url, json.dumps(payload).encode(), {"content-type": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def expected_health(root: Path = ROOT) -> dict:
    metadata = json.loads((root / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    return {"status": "ok", "model_version": metadata["artifact_sha256"][:12]}


def check_health(host: str, expected: dict, *, attempts=40, interval=10,
                 sleep=time.sleep, fetch=fetch_json, log=print) -> dict:
    """Poll /health until it reports the expected values (a stale revision would not)."""
    last = None
    for _ in range(attempts):
        try:
            body = fetch(f"{host}/health")
            if all(body.get(key) == value for key, value in expected.items()):
                return body
            last = f"unexpected health response {body}"
        except Exception as error:  # noqa: BLE001 - a cold start can time out or 5xx
            last = repr(error)
        log(f"Waiting for {host}/health ({last})")
        sleep(interval)
    raise RuntimeError(f"{host}/health never matched {expected}; last: {last}")


def check_contract(host: str, model_version: str, booking: dict, *,
                   post=post_json, fetch=fetch_json) -> dict:
    """Score the sample booking, confirm `country` is refused and /monitoring answers."""
    status, scored = post(f"{host}/predict", {"booking": booking})
    if status != 200 or scored.get("model_version") != model_version:
        raise RuntimeError(f"/predict returned {status}: {scored}")
    if not 0 <= scored["cancellation_probability"] <= 1:
        raise RuntimeError(f"/predict returned an invalid probability: {scored}")
    status, refused = post(f"{host}/predict", {"booking": {**booking, "country": "PRT"}})
    if status != 422:
        raise RuntimeError(f"A booking with country was not rejected: {status} {refused}")
    monitoring = fetch(f"{host}/monitoring")
    if monitoring.get("model_version") != model_version:
        raise RuntimeError(f"/monitoring reports another model: {monitoring}")
    return scored


def main(argv: list[str]) -> None:
    host = argv[1].rstrip("/")
    expected = expected_health()
    check_health(host, expected)
    booking = json.loads(SAMPLE_BOOKING.read_text(encoding="utf-8"))
    scored = check_contract(host, expected["model_version"], booking)
    print(f"Live: {host}/docs serves model {expected['model_version']}; "
          f"sample booking risk_score={scored['risk_score']:.4f}")


if __name__ == "__main__":
    main(sys.argv)

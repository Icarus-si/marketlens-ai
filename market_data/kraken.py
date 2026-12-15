"""Kraken spot daily candles. Fail the refresh on incomplete or ambiguous history."""
import time

import numpy as np
import pandas as pd
import requests

PAIRS = {
    "BTC": ("XBTUSD", "XXBTZUSD"),
    "ETH": ("ETHUSD", "XETHZUSD"),
    "SOL": ("SOLUSD", "SOLUSD"),
    "DOGE": ("DOGEUSD", "XDGUSD"),
    "XRP": ("XRPUSD", "XXRPZUSD"),
}
URL = "https://api.kraken.com/0/public/OHLC"


def parse_daily(payload, asset, started):
    _, key = PAIRS[asset]
    result = payload.get("result") if isinstance(payload, dict) else None
    if (not isinstance(result, dict) or payload.get("error") != []
            or set(result) != {key, "last"}):
        raise ValueError(f"Unexpected Kraken response for {asset}")
    rows = result[key]
    if not isinstance(rows, list) or not all(
        isinstance(row, list) and len(row) == 8 and type(row[0]) is int
        and all(type(value) in (int, float, str) for value in row[1:7])
        for row in rows
    ):
        raise ValueError(f"Invalid Kraken candles for {asset}")

    dates = pd.to_datetime([row[0] for row in rows], unit="s", utc=True)
    today = started.tz_convert("UTC").normalize()
    # Require the live trailer so a stale, formerly unfinished bar cannot pass.
    expected = pd.date_range(end=today, periods=366, freq="D")
    if not dates.is_monotonic_increasing or not dates.is_unique or not dates[-366:].equals(expected):
        raise ValueError(f"Incomplete Kraken daily history for {asset}")

    frame = pd.DataFrame(
        [[*row[1:5], row[6]] for row in rows[-366:-1]],
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=dates[-366:-1].rename("Date"),
    ).astype(float)
    if (not np.isfinite(frame).all().all() or (frame.Volume < 0).any()
            or (frame.Low <= 0).any()
            or (frame.Low > frame[["Open", "Close"]].min(axis=1)).any()
            or (frame.High < frame[["Open", "Close"]].max(axis=1)).any()):
        raise ValueError(f"Invalid Kraken OHLCV for {asset}")
    return frame


def download_daily(asset, started):
    pair, _ = PAIRS[asset]
    for attempt in range(3):
        # Sequential collector. Pace every request, including retries and pair changes.
        time.sleep((1.1, 2, 4)[attempt])
        try:
            response = requests.get(URL, params={"pair": pair, "interval": 1440},
                                    timeout=(5, 15), allow_redirects=False)
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise
            continue
        if response.status_code == 429 or 500 <= response.status_code < 600:
            retry_after = response.headers.get("Retry-After", "0")
            if not retry_after.isdecimal() or int(retry_after) > 30:
                raise RuntimeError("Kraken requested extended backoff")
            if attempt < 2 and int(retry_after):
                time.sleep(int(retry_after))
            continue
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and payload.get("error") in (
            ["EAPI:Rate limit exceeded"], ["EService:Unavailable"]
        ):
            continue
        return parse_daily(payload, asset, started)
    raise RuntimeError(f"Kraken retry limit reached for {asset}")

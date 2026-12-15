import os
import unittest
from unittest.mock import Mock, call, patch

import pandas as pd
import requests

from market_data import kraken, price_scraper


class KrakenTests(unittest.TestCase):
    def setUp(self):
        self.started = pd.Timestamp("2026-12-15T04:00Z")
        self.days = pd.date_range(end=self.started.normalize(), periods=370)
        self.rows = [[int(day.timestamp()), "10", "12", "9", "11", "10.5", "2.75", 8]
                     for day in self.days]
        self.payload = {"error": [], "result": {"last": 1, "XXBTZUSD": self.rows}}
        self.sleep = self.enterContext(patch.object(kraken.time, "sleep"))
        self.get = self.enterContext(patch.object(kraken.requests, "get"))
        self.yahoo = self.enterContext(patch.object(price_scraper.yf, "download"))
        self.enterContext(patch.dict(os.environ, MARKETLENS_KRAKEN_ENABLED="1"))

    def response(self, status=200, payload=None):
        response = Mock(status_code=status, headers={})
        response.json.return_value = self.payload if payload is None else payload
        return response

    def test_complete_window_and_base_volume(self):
        self.rows[-1][4] = "999"
        frame = kraken.parse_daily(self.payload, "BTC", self.started)
        self.assertTrue(frame.index.equals(self.days[-366:-1]))
        self.assertTrue(frame.Close.eq(11).all())
        self.assertTrue(frame.Volume.eq(2.75).all())

    def test_all_mappings_and_metadata(self):
        for asset, (pair, key) in kraken.PAIRS.items():
            self.get.return_value = self.response(payload={
                "error": [], "result": {key: self.rows, "last": 1}})
            frame = price_scraper.download_ticker(
                asset, asset + "-USD", "1y", "1d", "asset", self.started)
            self.assertEqual(len(frame), 365)
            self.assertTrue(frame.data_provider.eq("Kraken").all())
            self.assertTrue(frame.volume_unit.eq(asset).all())
            self.assertTrue(frame.ticker.eq(asset + "-USD").all())
            self.assertEqual(self.get.call_args.kwargs["params"], {"pair": pair, "interval": 1440})
            self.assertEqual(self.get.call_args.kwargs["timeout"], (5, 15))
        self.assertEqual(self.sleep.call_args_list, [call(1.1)] * 5)
        self.yahoo.assert_not_called()

    def test_bad_envelopes(self):
        for payload in [None, {}, {"error": ["bad"]}, dict(self.payload, error=["bad"]),
                        {"error": [], "result": {"last": 1, "SOLUSD": self.rows}}]:
            with self.assertRaises(ValueError):
                kraken.parse_daily(payload, "BTC", self.started)

    def test_reject_stale_gap_duplicate_shift_short_and_malformed(self):
        for rows in [self.rows[:-1], self.rows[:-4] + self.rows[-3:],
                     self.rows + self.rows[-1:], self.rows[-365:], [[]],
                     self.rows[:-1] + [[self.rows[-1][0] + 1, *self.rows[-1][1:]]]]:
            self.payload["result"]["XXBTZUSD"] = rows
            with self.assertRaises(ValueError):
                kraken.parse_daily(self.payload, "BTC", self.started)

    def test_invalid_ohlcv(self):
        for field, value in [(1, "NaN"), (2, "inf"), (2, "10"), (3, "0"), (6, True),
                             (4, "8"), (6, "-1"), (6, "bad")]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                row = self.rows[-2].copy()
                row[field] = value
                self.payload["result"]["XXBTZUSD"] = self.rows[:-2] + [row, self.rows[-1]]
                kraken.parse_daily(self.payload, "BTC", self.started)

    def test_transient_retry(self):
        limited = self.response(429)
        limited.headers["Retry-After"] = "3"
        self.get.side_effect = [limited, self.response(503), self.response()]
        self.assertEqual(len(kraken.download_daily("BTC", self.started)), 365)
        self.assertIn(call(3), self.sleep.call_args_list)
        self.assertEqual(self.get.call_count, 3)

    def test_timeout_bound(self):
        self.get.side_effect = requests.Timeout()
        with self.assertRaises(requests.Timeout):
            kraken.download_daily("BTC", self.started)
        self.assertEqual(self.get.call_count, 3)

    def test_api_rate_limit_bound(self):
        self.get.return_value = self.response(payload={"error": ["EAPI:Rate limit exceeded"]})
        with self.assertRaises(RuntimeError):
            kraken.download_daily("BTC", self.started)
        self.assertEqual(self.get.call_count, 3)

    def test_failure_never_publishes_or_falls_back(self):
        self.get.return_value = self.response(payload={"error": ["EQuery:Unknown asset pair"]})
        self.yahoo.return_value = pd.DataFrame(
            {"Open": [1], "High": [2], "Low": [1], "Close": [2], "Volume": [3]},
            index=self.days[:1].rename("Date"),
        )
        with patch.object(price_scraper, "write_csv") as save, self.assertRaises(RuntimeError):
            price_scraper.fetch_prices()
        save.assert_not_called()
        self.assertEqual(self.get.call_count, 5)
        self.assertEqual({c.args[0] for c in self.yahoo.call_args_list},
                         {"AAPL", "TSLA", "NVDA", "MSFT", "AMZN", "META", "GOOGL", "^GSPC"})

    def test_disabled(self):
        os.environ.pop("MARKETLENS_KRAKEN_ENABLED")
        self.assertIsNone(price_scraper.download_ticker(
            "BTC", "BTC-USD", "1y", "1d", "asset", self.started))
        self.get.assert_not_called()
        self.yahoo.assert_not_called()

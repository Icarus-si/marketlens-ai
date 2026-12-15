"""Offline Phase 1 regression tests. All writes target temporary directories."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import pipeline_io as storage
import update_pipeline as pipeline
from market_data import price_scraper
from scrapers import news_scraper
from sentiment import finbert_sentiment as finbert


def news():
    return pd.DataFrame([
        dict(asset=a, title=f"Long synthetic headline about {a}", source_name="Test",
             published_at="Mon, 14 Dec 2026 03:36:33 GMT", url=f"https://test.invalid/{a}")
        for a in sorted(storage.ASSETS)
    ])


def prices():
    rows = []
    for asset in storage.ASSETS | {"SP500"}:
        crypto = asset in storage.CRYPTO
        benchmark = asset == "SP500"
        ticker = "^GSPC" if benchmark else asset + ("-USD" if crypto else "")
        for date in pd.date_range("2025-12-15", "2026-12-14", freq="D" if crypto else "B"):
            rows.append(dict(asset=asset, ticker=ticker, Date=date,
                             data_type="benchmark" if benchmark else "asset",
                             Open=10, High=12, Low=9, Close=11, Volume=1,
                             daily_return=0, daily_range_pct=0, intraday_return=0, overnight_gap_pct=0))
    return pd.DataFrame(rows)


def fixtures():
    raw = news()
    scored = raw.assign(sentiment_label="neutral", sentiment_confidence=.9, sentiment_score=0)
    quality = scored.assign(quality_status="Keep", quality_flag="ok",
                            asset_relevance="Matched", relevance_reason="test")
    result = dict(news_raw=raw, news_scored=scored, news_quality_report=quality, market_prices=prices())
    for filename, columns in storage.SCHEMAS.items():
        name = Path(filename).stem
        if name in result:
            continue
        frame = pd.DataFrame([{c: 1 for c in columns.split()}])
        if "article_key" in frame:
            frame = frame.reindex([0]*len(raw)).reset_index(drop=True)
            frame["article_key"] = raw.url
            frame["title"] = raw.title
            frame["assets"] = raw.asset
            frame["article_counted"] = True
        elif "asset" in frame:
            frame = frame.reindex([0]*len(raw)).reset_index(drop=True)
            frame["asset"] = raw.asset
            if "intelligence_rank" in frame:
                frame["intelligence_rank"] = range(1, len(raw)+1)
        else:
            frame["article_count"] = len(raw)
        result[name] = frame
    return result


class Reliability(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ))
        # Exercise the mocked pipeline stages with the provider gate open.
        os.environ["MARKETLENS_KRAKEN_ENABLED"] = "1"
        os.environ.pop("MARKETLENS_PREVIOUS_DIR", None)
        self.enterContext(patch.object(pipeline, "DATA_DIR", self.root))
        self.raw = self.root / "news_raw.csv"

    def status(self):
        return json.loads((self.root / "pipeline_status.json").read_text())

    def test_unreadable_archive_stops_before_network(self):
        with patch.object(news_scraper, "DATA_DIR", self.root), patch.object(news_scraper.requests, "Session") as get:
            for content in (b"\xff", b"asset,url\nAAPL,url\n", b"", b'asset,url\n"broken'):
                self.raw.write_bytes(content)
                with self.assertRaises((ValueError, storage.csv.Error)):
                    news_scraper.scrape_news()
                self.assertEqual(content, self.raw.read_bytes())
            get.assert_not_called()

    def test_missing_archive_with_scored_history(self):
        (self.root / "news_scored.csv").write_bytes(b"prior history")
        with patch.object(news_scraper, "DATA_DIR", self.root), patch.object(
                news_scraper.requests, "Session") as get:
            with self.assertRaisesRegex(RuntimeError, "Raw archive missing"):
                news_scraper.scrape_news()
            get.assert_not_called()
        self.assertFalse(self.raw.exists())

    def test_feed_update_preserves_unrelated_history(self):
        frame = news()
        frame.to_csv(self.raw, index=False)
        rss = """<rss><channel><item><title>Revised headline</title>
        <link>https://test.invalid/AAPL</link><pubDate>Mon, 14 Dec 2026 03:36:33 GMT</pubDate>
        <source>Test</source></item></channel></rss>"""
        with patch.object(news_scraper, "DATA_DIR", self.root), patch.object(
                news_scraper.requests, "Session") as session, patch.object(news_scraper.time, "sleep"):
            session.return_value.get.return_value.content = rss.encode()
            news_scraper.scrape_news(["AAPL"])
        revised = storage.read_checked(self.raw)
        self.assertEqual(storage.keys(frame, "asset url"), storage.keys(revised, "asset url"))
        self.assertEqual(revised.loc[revised.asset == "AAPL", "title"].item(), "Revised headline")

    def test_truncated_and_empty_write_preserve_archive(self):
        original = news()
        original.to_csv(self.raw, index=False)
        before = self.raw.read_bytes()
        for frame in (original.iloc[:0], original.iloc[1:], original.drop(columns="title")):
            with self.assertRaises(ValueError):
                storage.write_csv(frame, self.raw)
            self.assertEqual(before, self.raw.read_bytes())
        with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                storage.write_csv(original, self.raw)
        self.assertEqual(before, self.raw.read_bytes())

    def test_preserve_keys_and_backup(self):
        frame = news()
        frame.to_csv(self.raw, index=False)
        before = self.raw.read_bytes()
        with self.assertRaisesRegex(ValueError, "lose news"):
            storage.write_csv(frame.assign(url=frame.url+"2"), self.raw)
        storage.write_csv(frame.assign(title="Updated title"), self.raw)
        self.assertEqual(before, next(self.root.glob("backups/*/news_raw.csv")).read_bytes())

    def test_only_changed_title_rescored(self):
        frame = news()
        scored = self.root / "news_scored.csv"
        frame.assign(sentiment_label="neutral", sentiment_score=0.0,
                     sentiment_confidence=.8).to_csv(scored, index=False)
        frame.loc[0, "title"] = "Changed title"
        frame.to_csv(self.raw, index=False)
        prediction = pd.DataFrame(dict(sentiment_label=["positive"], sentiment_score=[.9],
                                       sentiment_confidence=[.9]))
        with patch.object(finbert, "DATA_DIR", self.root), patch.object(
                finbert, "score_headlines", return_value=prediction) as infer:
            finbert.main()
            finbert.main()
            infer.assert_called_once_with(["Changed title"])
        self.assertEqual(pd.read_csv(scored).sentiment_score.sum(), .9)

    def test_download_failures(self):
        path = self.root / "market_prices.csv"
        path.write_bytes(b"original")
        for missing in ({"SP500"}, {"MSFT"}, storage.ASSETS | {"SP500"}):
            def download(asset, **kwargs):
                return None if asset in missing else pd.DataFrame({"asset": [asset]})
            with patch.object(price_scraper, "OUTPUT_FILE", path), patch.object(
                    price_scraper, "download_ticker", side_effect=download):
                with self.assertRaises(RuntimeError):
                    price_scraper.fetch_prices()
            self.assertEqual(path.read_bytes(), b"original")

    def test_provider_preflight_preserves_saved_run(self):
        status = self.root / "pipeline_status.json"
        status.write_text('{"status":"success"}')
        with patch.object(pipeline.subprocess, "run") as launch:
            for value in (None, "0", "true"):
                if value is None:
                    os.environ.pop("MARKETLENS_KRAKEN_ENABLED", None)
                else:
                    os.environ["MARKETLENS_KRAKEN_ENABLED"] = value
                self.assertEqual(pipeline.main(), 2)
            launch.assert_not_called()
        self.assertFalse((self.root / "runs").exists())
        self.assertEqual(self.status(), {"status": "success"})

    def test_market_integrity(self):
        frame = prices()
        path = self.root / "market_prices.csv"
        with self.assertRaisesRegex(ValueError, "Truncated"):
            storage.write_csv(frame[frame.Date > pd.Timestamp("2026-12-01")], path)
        self.assertFalse(path.exists())
        storage.write_csv(frame, path)
        before = path.read_bytes()
        for bad in (frame[frame.asset != "SP500"], frame.iloc[1:],
                    frame[frame.Date != pd.Timestamp("2026-12-13")],
                    frame[frame.Date < pd.Timestamp("2026-12-14")],
                    frame.assign(Close=float("inf"))):
            with self.assertRaises(ValueError):
                storage.write_csv(bad, path)
            self.assertEqual(before, path.read_bytes())

    def test_lock_released_and_overlap_rejected(self):
        with pipeline.pipeline_lock(self.root):
            with patch.object(pipeline, "execute") as execute:
                self.assertEqual(pipeline.main(), 1)
                execute.assert_not_called()
        with pipeline.pipeline_lock(self.root):
            pass

    def test_stale_live_file_cannot_satisfy_stage(self):
        news().to_csv(self.raw, index=False)
        with patch.object(pipeline.subprocess, "run"):
            self.assertEqual(pipeline.main(), 1)
        self.assertEqual(self.status()["status"], "failed")
        self.assertEqual(self.status()["completed"], [])

    def test_missing_event_detected(self):
        frames = fixtures()
        frames["event_intelligence_ranking"] = frames["event_intelligence_ranking"].iloc[1:]
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            pipeline.reconcile(frames)

    def test_restart_recovers_interrupted_publication(self):
        state = dict(id="test", status="publishing")
        backup = self.root/"runs"/"test"/"previous"/self.raw.name
        backup.parent.mkdir(parents=True)
        backup.write_bytes(b"last successful")
        self.raw.write_bytes(b"interrupted")
        pipeline.record(self.root, state)
        pipeline.recover(self.root)
        self.assertEqual(self.raw.read_bytes(), backup.read_bytes())
        self.assertEqual(self.status()["status"], "failed")

    def test_old_timestamp_rejected(self):
        def stale(command, env, **kwargs):
            output = Path(env["MARKETLENS_STAGE_DIR"])/self.raw.name
            news().to_csv(output, index=False)
            os.utime(output, (1000000000, 1000000000))
        with patch.object(pipeline.subprocess, "run", side_effect=stale):
            self.assertEqual(pipeline.main(), 1)
        self.assertEqual(self.status()["completed"], [])
        self.assertFalse(self.raw.exists())

    def test_success_and_failed_publication_rollback(self):
        frames = fixtures()
        def stage(command, env, **kwargs):
            for _, module, outputs in pipeline.STEPS:
                if module == command[-1]:
                    for name in outputs:
                        frames[Path(name).stem].to_csv(Path(env["MARKETLENS_STAGE_DIR"])/name, index=False)
        with patch.object(pipeline.subprocess, "run", side_effect=stage):
            pipeline.execute(self.root)
            success = self.status()
            self.assertEqual(success["status"], "success")
            self.assertEqual(len(success["completed"]), 9)
            before = {n: (self.root/n).read_bytes() for n in storage.SCHEMAS}
            for name in ("news_raw", "news_scored", "news_quality_report"):
                frames[name]["title"] = "Changed synthetic headline"
            def fail_once(source, target):
                if source.parent.name == "stage" and target.name == "news_scored.csv":
                    raise OSError("publication failure")
                storage.copy_atomic(source, target)
            with patch.object(pipeline, "copy_atomic", side_effect=fail_once):
                self.assertEqual(pipeline.main(), 1)
            self.assertEqual(self.status()["status"], "failed")
            self.assertEqual(before, {n: (self.root/n).read_bytes() for n in storage.SCHEMAS})
            self.assertEqual(before[self.raw.name], (self.root/"runs"/success["id"]/"stage"/self.raw.name).read_bytes())

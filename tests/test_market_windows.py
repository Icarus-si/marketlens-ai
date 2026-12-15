"""Offline checks for capture time, retrospective evidence and event filters."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from market_windows import close_times, completed_prices, evidence_for_event, verified_windows


def prices():
    return pd.DataFrame({
        "Date": pd.date_range("2025-06-01", periods=8, tz="UTC"),
        "asset": "BTC", "Close": 10,
        "collection_started_utc": "2025-06-08T12:00:00Z",
    })


def event():
    return dict(asset="BTC", narrative_id=1, market_event_date="2025-06-01",
                post_event_observations=6, intelligence_rank=1, intelligence_score=65,
                intelligence_tier="Medium", event_score=70, event_credibility_band="High",
                narrative="Synthetic news", ranking_market_status="Partial",
                market_observations_sufficient=True, article_count=3, average_event_sentiment=.2,
                ranking_market_return_pct=1, ranking_market_reaction_score=10,
                score_coverage_pct=100, ranking_sentiment_alignment_score=100)


def articles():
    return pd.DataFrame(dict(narrative_id=[1, 1, 1, 1, 2], article_counted=[True, True, True, False, True],
                             assets=["BTC, ETH", "BTC", "ETH", "BTC", "BTC"],
                             published_at=["2025-06-05T00:00:00Z", "2025-06-05T00:00:01Z",
                                           "2025-06-06T00:00:00Z", "2025-06-07", "2025-06-08"],
                             title="Synthetic"))


class MarketWindows(unittest.TestCase):
    def test_offline_update_controls(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ):
            os.environ.pop("MARKETLENS_KRAKEN_ENABLED", None)
            app = Path(folder) / "dashboard" / "app.py"
            app.parent.mkdir()
            shutil.copyfile(Path(__file__).resolve().parents[1] / "dashboard" / "app.py", app)
            ui = AppTest.from_file(str(app), default_timeout=20).run()
            self.assertFalse(ui.exception)
            self.assertTrue(any("Live updates unavailable" in m.value for m in ui.sidebar.info))
            self.assertTrue(next(b for b in ui.button if b.label.startswith("Run full")).disabled)
            self.assertFalse(next(b for b in ui.button if b.label.startswith("Reload saved")).disabled)
            ui.session_state["last_pipeline_result"] = dict(returncode=1, output="Stage 3 failed", finished="test")
            ui.radio(key="workspace").set_value("System Health").run()
            self.assertFalse(ui.exception)
            self.assertTrue(any("published only after" in m.value for m in ui.error))
            self.assertFalse(any("partially updated" in m.value for m in [*ui.error, *ui.warning]))
            os.environ["MARKETLENS_KRAKEN_ENABLED"] = "1"
            ui.run()
            self.assertFalse(next(b for b in ui.button if b.label.startswith("Run full")).disabled)

    def test_capture_time_controls_reaction_and_alignment_inputs(self):
        import event_impact_engine as impact
        import event_intelligence_ranking as ranking

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pd.DataFrame([dict(narrative_id=1, narrative="Test", total_score=70,
                               classification="Test")]).to_csv(root/"events.csv", index=False)
            pd.DataFrame([dict(narrative_id=1, assets="BTC", article_counted=True,
                               published_at="2025-06-01T12:00:00Z", sentiment_score=.5)]
                         ).to_csv(root/"articles.csv", index=False)
            for captured, expected in (("2025-06-05T12:00:00Z", 2), ("2025-06-06T00:00:00Z", 3)):
                frame = prices().iloc[:5].assign(collection_started_utc=captured, Volume=100,
                                                 Close=[9, 10, 11, 12, 13], daily_range_pct=1)
                frame.to_csv(root/"prices.csv", index=False)
                with patch.multiple(impact, PRICES_FILE=root/"prices.csv", ARTICLES_FILE=root/"articles.csv",
                                    NARRATIVES_FILE=root/"events.csv"):
                    _, support, bars = impact.load_data()
                row = impact.calculate_event_impact("1", "BTC", support, bars, {}, {})
                self.assertEqual(row["post_event_observations"], expected)
                result = ranking.calculate_market_reaction(pd.DataFrame([row]).assign(benchmark_applied_bool=False))
                result = ranking.calculate_sentiment_alignment(result)
                for column in ("ranking_market_reaction_score", "ranking_sentiment_alignment_score"):
                    self.assertEqual(pd.isna(result.at[0, column]), expected < 3)

    def test_stock_close_and_daylight_saving(self):
        frame = pd.DataFrame(dict(asset=["AAPL", "SP500", "BTC"],
                                  Date=["2025-01-06", "2025-07-07", "2025-07-07"]))
        self.assertEqual(close_times(frame).dt.strftime("%d %H:%M").tolist(),
                         ["06 21:00", "07 20:00", "08 00:00"])
        frame["collection_started_utc"] = ["2025-01-06T20:59:59Z", "2025-07-07T20:00:00Z",
                                           "2025-07-07T23:59:59Z"]
        self.assertEqual(completed_prices(frame, None).asset.tolist(), ["SP500"])

    def test_legacy_capture_time(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"prices.csv"
            frame = prices().drop(columns="collection_started_utc")
            frame.to_csv(path, index=False)
            then = pd.Timestamp("2025-06-04T12:00:00Z").timestamp()
            os.utime(path, (then, then))
            self.assertEqual(len(completed_prices(frame, path)), 3)

    def test_incomplete_bar_cannot_supply_third_or_seventh_return(self):
        for n in (3, 7):
            frame = prices().assign(collection_started_utc=f"2025-06-0{n+1}T12:00:00Z")
            available = completed_prices(frame, None)
            saved = pd.DataFrame([dict(event(), post_event_observations=n)])
            self.assertTrue(verified_windows(saved, available).empty)
            saved["post_event_observations"] = n-1
            checked = verified_windows(saved, available)
            self.assertEqual(len(checked), 1)
            self.assertTrue(pd.isna(checked.iloc[0][f"end_{n}"]))

    def test_counted_evidence_and_exact_cutoff(self):
        checked = verified_windows(pd.DataFrame([event()]), completed_prices(prices(), None))
        narrative, asset = evidence_for_event(articles(), checked.iloc[0])
        self.assertEqual(len(narrative), 3)
        self.assertEqual(narrative.published_at.max()-narrative.published_at.min(), pd.Timedelta(days=1))
        self.assertEqual(asset["After 3 obs?"].tolist(), ["Yes", "No"])
        self.assertEqual(asset["After 7 obs?"].tolist(), ["Pending", "Pending"])

    def test_stock_window_skips_weekend(self):
        bars = pd.DataFrame(dict(asset="MSFT", Close=1,
                                 Date=["2025-07-10", "2025-07-11", "2025-07-14", "2025-07-15"]))
        report = dict(event(), asset="MSFT", market_event_date="2025-07-10", post_event_observations=3)
        checked = verified_windows(pd.DataFrame([report]), bars)
        self.assertEqual(checked.iloc[0].end_3, pd.Timestamp("2025-07-15T20:00:00Z"))

    def test_event_page_reset_and_evidence(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            app = root/"dashboard"/"app.py"
            app.parent.mkdir()
            shutil.copyfile(Path(__file__).resolve().parents[1]/"dashboard"/"app.py", app)
            data = root/"data"
            data.mkdir()
            prices().to_csv(data/"market_prices.csv", index=False)
            articles().to_csv(data/"validated_articles_v4.csv", index=False)
            pd.DataFrame([event()]).to_csv(data/"event_intelligence_ranking.csv", index=False)
            ui = AppTest.from_file(str(app), default_timeout=20).run()
            ui.radio[0].set_value("Event Intelligence").run()
            self.assertFalse(ui.exception)
            self.assertFalse(ui.error, [e.value for e in ui.error])
            self.assertTrue(any("Duration 1 days" in c.value for c in ui.caption))
            self.assertTrue(any("2 narrative articles" in w.value for w in ui.warning))
            for key, value in zip(("event_asset_filter", "event_tier_filter", "event_credibility_filter"),
                                  ("BTC", "Medium", "High")):
                ui.selectbox(key=key).select(value)
            ui.run()
            next(b for b in ui.button if b.label == "Reset filters").click().run()
            self.assertFalse(ui.exception)
            self.assertEqual([s.value for s in ui.selectbox][:3], ["All assets", "All tiers", "All levels"])

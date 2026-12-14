"""CSV contracts and same-volume publication for the production pipeline."""
import csv
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import pandas as pd

from config import TICKER_ALIASES

ASSETS = set(TICKER_ALIASES)
CRYPTO = {"BTC", "ETH", "SOL", "DOGE", "XRP"}
RAW = "asset source_name title published_at url"
SCORED = RAW + " sentiment_label sentiment_confidence sentiment_score"
ARTICLES = "article_key title url source_name published_at sentiment_score assets clean_title narrative_id narrative"
SOURCE = " publisher_type normalised_publisher attributed_origin source_origin duplicate_group duplicate_type duplicate_confidence similarity_score duplicate_count"
IMPACT = ("narrative_id asset narrative market_event_date baseline_date impact_status event_score "
          "article_count publisher_count editorial_publisher_count wire_service_count "
          "benchmark_applied benchmark_status excess_return_3obs_pct return_3d "
          "observations_available_3d observations_available_7d volatility_adjusted_return_3obs "
          "volume_change_3obs_pct range_change_3obs_pct sentiment_return_alignment_3obs")
SCHEMAS = {
    "news_raw.csv": RAW,
    "news_scored.csv": SCORED,
    "news_quality_report.csv": SCORED + " quality_status quality_flag asset_relevance relevance_reason",
    "market_prices.csv": "Date asset ticker data_type Open High Low Close Volume daily_return daily_range_pct intraday_return overnight_gap_pct",
    "narratives.csv": "narrative_id narrative article_count average_sentiment assets example_headline latest_article example_url",
    "narrative_articles.csv": ARTICLES,
    "source_intelligence.csv": ARTICLES + SOURCE + " headline_hash normalised_title",
    "validated_articles_v4.csv": ARTICLES + SOURCE + " coverage_status article_counted is_commentary is_specific_event",
    "validated_narratives_v4.csv": ("rank event_key narrative_id narrative assets total_score classification validation_reasons "
                                   "article_count publisher_count editorial_publisher_count wire_service_count "
                                   "corporate_source_count average_sentiment commentary_ratio specific_event_ratio"),
    "event_impact_report.csv": IMPACT,
    "event_intelligence_ranking.csv": IMPACT + " intelligence_rank intelligence_score intelligence_tier score_coverage_pct ranking_explanation",
}


def previous(path):
    root = os.getenv("MARKETLENS_PREVIOUS_DIR")
    return Path(root) / path.name if root else path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(df, columns):
    return set(df[columns.split()].itertuples(index=False, name=None))


def check_prices(df, prior):
    expected = ASSETS | {"SP500"}
    require(set(df.asset) == expected, f"Incomplete price coverage: {expected ^ set(df.asset)}")
    dates = pd.to_datetime(df.Date, utc=True).dt.normalize()
    require(dates.notna().all(), "Invalid price dates")
    values = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    require(np.isfinite(values).all().all() and (values.Volume >= 0).all()
            and (values.drop(columns="Volume") > 0).all().all(), "Invalid OHLCV")
    sessions = {}
    for asset, group in df.groupby("asset"):
        benchmark = asset == "SP500"
        ticker = "^GSPC" if benchmark else asset + ("-USD" if asset in CRYPTO else "")
        require(group.ticker.eq(ticker).all() and group.data_type.eq(
            "benchmark" if benchmark else "asset").all(), f"Invalid mapping for {asset}")
        days = dates.loc[group.index]
        require(days.is_unique, f"Duplicate prices for {asset}")
        sessions[asset] = set(days)
    for asset in ASSETS:
        days = sessions[asset]
        if asset in CRYPTO:
            require(days == sessions["BTC"] and len(days) == (max(days)-min(days)).days + 1,
                    f"Incomplete crypto history for {asset}")
        else:
            require(days == sessions["SP500"], f"Benchmark session mismatch for {asset}")
    # The production download requests one year of daily observations. Allow
    # calendar boundaries and holiday closures at the ends of the window.
    for asset in ("BTC", "SP500"):
        days = sessions[asset]
        require((max(days) - min(days)).days >= 358, f"Truncated annual history for {asset}")
    require(abs((max(sessions["BTC"]) - max(sessions["SP500"])).days) <= 5,
            "Stock and crypto price windows disagree")
    if prior is not None and prior.is_file():
        old = pd.read_csv(prior, usecols=["Date", "asset"])
        for asset, group in old.groupby("asset"):
            days = sessions[asset]
            history = set(pd.to_datetime(group.Date, utc=True).dt.normalize())
            # A rolling year may lose old sessions only as its end advances.
            shift = max(days) - max(history)
            require(shift.days >= 0 and min(days) <= min(history) + shift + pd.Timedelta(days=4)
                    and {d for d in history if d >= min(days)} <= days,
                    f"Regressed price history for {asset}")


def read_checked(path, name=None, prior=None):
    name = name or path.name
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        missing = set(SCHEMAS[name].split()) - set(header)
        require(not missing and len(header) == len(set(header)), f"{name}: invalid schema {missing}")
        require(all(len(row) == len(header) for row in rows), f"{name}: malformed row")
    df = pd.read_csv(path, keep_default_na=False)
    require(not df.empty, f"{name}: empty dataset")
    if name.startswith("news_"):
        require(set(df.asset) == ASSETS, f"{name}: incomplete asset coverage")
        require(not df.duplicated(["asset", "url"]).any(), f"{name}: duplicate keys")
        for col in ("title", "url", "published_at"):
            require(df[col].astype(str).str.strip().ne("").all(), f"{name}: blank {col}")
        require(pd.to_datetime(df.published_at, format="mixed", errors="coerce", utc=True).notna().all(),
                f"{name}: invalid publication date")
        if name == "news_raw.csv":
            require(set(header) == set(RAW.split()), "Unexpected archive columns; inspect before updating")
        if name == "news_raw.csv" and prior is not None and prior.is_file():
            old = read_checked(prior)
            require(keys(old, "asset url") <= keys(df, "asset url"), "Archive would lose news")
        if name != "news_raw.csv":
            require(df.sentiment_label.str.lower().isin(["positive", "neutral", "negative"]).all()
                    and df.sentiment_confidence.astype(float).between(0, 1).all()
                    and df.sentiment_score.astype(float).between(-1, 1).all(), "Incomplete sentiment")
        if "quality_status" in df:
            require(df.quality_status.isin(["Keep", "Review", "Exclude"]).all(), "Invalid quality")
    elif name == "market_prices.csv":
        check_prices(df, prior)
    else:
        cols = ["article_key"] if "article_key" in df else ["narrative_id"]
        if "asset" in df:
            cols.append("asset")
            require(set(df.asset) <= ASSETS, f"{name}: invalid asset")
        require(not df.duplicated(cols).any() and not df[cols].eq("").any().any(),
                f"{name}: missing or duplicate keys")
        if name == "event_intelligence_ranking.csv":
            require(set(df.intelligence_rank) == set(range(1, len(df)+1))
                    and df.intelligence_score.astype(float).between(0, 100).all(), "Invalid ranking")
        if name == "validated_narratives_v4.csv":
            require(df.total_score.astype(float).between(0, 100).all(), "Invalid validation score")
    return df


@contextmanager
def replacement(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        yield temp
        with temp.open("rb+") as stream:
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, value):
    with replacement(path) as temp:
        temp.write_text(json.dumps(value, indent=2), encoding="utf-8")


def copy_atomic(source, path):
    with replacement(path) as temp:
        shutil.copy2(source, temp)


def write_csv(frame, path):
    path = Path(path)
    with replacement(path) as temp:
        frame.to_csv(temp, index=False, encoding="utf-8")
        result = read_checked(temp, path.name, previous(path))
        require(len(result) == len(frame), f"{path.name}: incomplete write")
        if path.exists():
            copy_atomic(path, path.parent / "backups" / uuid4().hex / path.name)

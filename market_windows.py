"""Observation timing shared by the impact engine and the dashboard."""
import pandas as pd

CRYPTO = {"BTC", "ETH", "SOL", "DOGE", "XRP"}


def close_times(prices):
    # Date identifies a session, even though the CSV encodes it at UTC midnight.
    days = pd.to_datetime(prices["Date"], utc=True, errors="coerce").dt.normalize()
    stocks = (days.dt.tz_localize(None) + pd.Timedelta(hours=16)).dt.tz_localize(
        "America/New_York").dt.tz_convert("UTC")
    return stocks.where(~prices.asset.isin(CRYPTO), days + pd.Timedelta(days=1))


def completed_prices(prices, path):
    """Use the original capture time, never today's clock alone for a saved bar."""
    if "collection_started_utc" in prices:
        captured = pd.to_datetime(prices.collection_started_utc, utc=True, errors="coerce")
        if captured.isna().any():
            raise ValueError("Invalid price collection timestamp")
    else:
        captured = pd.Timestamp(path.stat().st_mtime_ns, unit="ns", tz="UTC")
    closes = close_times(prices)
    return prices.loc[(closes <= captured) & (closes <= pd.Timestamp.now(tz="UTC"))].copy()


def verified_windows(events, prices):
    """Check saved windows against completed bars, including reports from older runs."""
    bars = prices.dropna(subset=["Close"]).copy()
    bars["session"] = pd.to_datetime(bars.Date, utc=True).dt.normalize()
    bars = bars.sort_values("session").drop_duplicates(["asset", "session"])
    bars["close_time"] = close_times(bars)
    groups = bars.groupby("asset")
    bars["available"] = groups.cumcount(ascending=False)
    for n in (3, 7):
        bars[f"end_{n}"] = groups.close_time.shift(-n)
    result = events.copy()
    result["session"] = pd.to_datetime(result.market_event_date, utc=True).dt.normalize()
    result = result.join(bars.set_index(["asset", "session"])[["available", "end_3", "end_7"]],
                         on=["asset", "session"])
    used = pd.to_numeric(result.post_event_observations, errors="coerce")
    safe = result.session.isna() | (used <= result.available)
    for n in (3, 7):
        result[f"end_{n}"] = result[f"end_{n}"].where(used >= n)
    return result.loc[safe].drop(columns=["session", "available"])


def evidence_for_event(articles, event):
    """Keep the narrative-wide evidence separate from the asset-specific subset."""
    counted = articles.article_counted.astype(str).str.lower().isin(["true", "1", "yes", "y"])
    rows = articles.loc[counted & (pd.to_numeric(articles.narrative_id, errors="coerce")
                                   == event["narrative_id"])].copy()
    rows["published_at"] = pd.to_datetime(rows.published_at, utc=True, errors="coerce", format="mixed")
    rows = rows.sort_values("published_at", ascending=False)
    for n in (3, 7):
        end = event[f"end_{n}"]
        label = f"After {n} obs?"
        rows[label] = "Unknown" if pd.notna(end) else "Pending"
        if pd.notna(end):
            known = rows.published_at.notna()
            rows.loc[known, label] = (rows.loc[known, "published_at"] > end).map(
                {True: "Yes", False: "No"})
    matches = rows.assets.fillna("").str.upper().str.split(r"\s*,\s*").map(
        lambda assets: event["asset"] in assets)
    return rows, rows.loc[matches].copy()

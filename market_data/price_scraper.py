
"""Download daily stock, cryptocurrency and benchmark market data."""

from pathlib import Path
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR
from market_data import kraken
from pipeline_io import CRYPTO
from pipeline_io import write_csv
import pandas as pd
import yfinance as yf


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_FILE = DATA_DIR / "market_prices.csv"


ASSET_TICKERS = {
    "AAPL": "AAPL",
    "TSLA": "TSLA",
    "NVDA": "NVDA",
    "MSFT": "MSFT",
    "AMZN": "AMZN",
    "META": "META",
    "GOOGL": "GOOGL",
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "DOGE": "DOGE-USD",
    "XRP": "XRP-USD",
}


BENCHMARK_TICKERS = {
    "SP500": "^GSPC",
}


# ============================================================
# DOWNLOAD AND PROCESS ONE TICKER
# ============================================================

def download_ticker(asset, ticker, period, interval, data_type, collection_started=None):

    print(f"\nDownloading {asset} ({ticker})...")

    try:

        if asset in CRYPTO:
            if os.getenv("MARKETLENS_KRAKEN_ENABLED") != "1":
                raise RuntimeError("Kraken disabled pending data usage approval")
            if (period, interval) != ("1y", "1d"):
                raise ValueError("Kraken requires a one-year daily window")
            data = kraken.download_daily(asset, collection_started)
            provider, unit = "Kraken", asset
        else:
            data = yf.download(
                ticker,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=True,
                threads=False,
                timeout=15,
            )
            provider = "Yahoo Finance"
            unit = "shares" if data_type == "asset" else "reported index volume (shares)"

        if data.empty:

            print(f"No data available for {asset}.")
            return None

        # Handle MultiIndex columns from newer yfinance versions.
        if isinstance(data.columns, pd.MultiIndex):

            data.columns = data.columns.get_level_values(0)

        data = data.reset_index()

        if "Date" not in data.columns and "Datetime" in data.columns:

            data = data.rename(
                columns={"Datetime": "Date"}
            )

        required_columns = {
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        }

        missing = required_columns - set(data.columns)

        if missing:

            print(
                f"Missing columns for {asset}: {sorted(missing)}"
            )

            return None

        # Convert timestamps to UTC.
        data["Date"] = pd.to_datetime(
            data["Date"],
            errors="coerce",
            utc=True,
        )

        numeric_columns = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]

        for column in numeric_columns:

            data[column] = pd.to_numeric(
                data[column],
                errors="coerce",
            )

        data = data.dropna(
            subset=[
                "Date",
                "Open",
                "High",
                "Low",
                "Close",
            ]
        ).copy()

        if data.empty:

            print(f"No valid rows for {asset}.")
            return None

        data["asset"] = asset
        data["ticker"] = ticker
        data["data_type"] = data_type
        data["data_provider"] = provider
        data["volume_unit"] = unit

        # ----------------------------------------------------
        # DAILY RETURN
        # ----------------------------------------------------

        data["daily_return"] = (
            data["Close"].pct_change() * 100
        )

        # ----------------------------------------------------
        # INTRADAY RETURN
        # ----------------------------------------------------

        data["intraday_return"] = (
            (data["Close"] - data["Open"])
            / data["Open"]
        ) * 100

        # ----------------------------------------------------
        # DAILY RANGE
        # ----------------------------------------------------

        data["daily_range_pct"] = (
            (data["High"] - data["Low"])
            / data["Close"]
        ) * 100

        # ----------------------------------------------------
        # OVERNIGHT GAP
        # ----------------------------------------------------

        previous_close = data["Close"].shift(1)

        data["overnight_gap_pct"] = (
            (data["Open"] - previous_close)
            / previous_close
        ) * 100

        print(
            f"{asset}: {len(data)} rows downloaded successfully."
        )

        return data

    except Exception as exc:

        print(f"Error downloading {asset}: {exc}")

        return None


# ============================================================
# MAIN DATA COLLECTION
# ============================================================

def fetch_prices(
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:

    collection_started = pd.Timestamp.now(tz="UTC")
    all_prices = []

    print("\n" + "=" * 65)
    print("          MARKET DATA COLLECTION ENGINE V2")
    print("=" * 65)

    # --------------------------------------------------------
    # DOWNLOAD STOCKS AND CRYPTO
    # --------------------------------------------------------

    print("\n[1/3] Downloading stocks and cryptocurrencies...")

    for asset, ticker in ASSET_TICKERS.items():

        data = download_ticker(
            asset=asset,
            ticker=ticker,
            period=period,
            interval=interval,
            data_type="asset",
            collection_started=collection_started,
        )

        if data is not None:

            all_prices.append(data)

    # --------------------------------------------------------
    # DOWNLOAD MARKET BENCHMARKS
    # --------------------------------------------------------

    print("\n[2/3] Downloading market benchmarks...")

    for asset, ticker in BENCHMARK_TICKERS.items():

        data = download_ticker(
            asset=asset,
            ticker=ticker,
            period=period,
            interval=interval,
            data_type="benchmark",
        )

        if data is not None:

            all_prices.append(data)

        else:

            print(
                f"WARNING: Benchmark {asset} was not downloaded."
            )

    # --------------------------------------------------------
    # VALIDATE RESULTS
    # --------------------------------------------------------

    if len(all_prices) != len(ASSET_TICKERS) + len(BENCHMARK_TICKERS):
        raise RuntimeError("Incomplete market download; previous dataset retained")

    print("\n[3/3] Combining and saving market data...")

    prices = pd.concat(
        all_prices,
        ignore_index=True,
    )

    prices = prices.sort_values(
        ["asset", "Date"]
    )

    prices = prices.drop_duplicates(
        subset=["asset", "Date"],
        keep="last",
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    prices["collection_started_utc"] = collection_started.isoformat()
    write_csv(prices, OUTPUT_FILE)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("          MARKET DATA COLLECTION COMPLETED")
    print("=" * 65)

    print(f"\nPeriod: {period}")
    print(f"Interval: {interval}")

    print(
        f"Assets and benchmarks downloaded: "
        f"{prices['asset'].nunique()}"
    )

    print(f"Total records: {len(prices)}")

    print("\nAvailable instruments:")

    print(
        prices.groupby(
            ["data_type", "asset"]
        ).size().to_string()
    )

    print("\nDate range:")

    print(f"Start: {prices['Date'].min()}")
    print(f"End:   {prices['Date'].max()}")

    print("\nBenchmark availability:")

    if "SP500" in prices["asset"].values:

        benchmark = prices[
            prices["asset"] == "SP500"
        ]

        print(
            f"S&P 500: {len(benchmark)} observations"
        )

        print(
            f"Benchmark start: {benchmark['Date'].min()}"
        )

        print(
            f"Benchmark end:   {benchmark['Date'].max()}"
        )

    else:

        print("WARNING: S&P 500 benchmark is missing.")

    print("\nNew data fields:")
    print("data_type: asset or benchmark")

    print("\nExisting market indicators preserved:")
    print(
        "Open, High, Low, Close, Volume, daily_return, "
        "intraday_return, daily_range_pct, overnight_gap_pct"
    )

    print("\nSaved to:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 65)

    return prices


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    fetch_prices(
        period="1y",
        interval="1d",
    )


import re
import warnings
from pathlib import Path

import numpy as np
from config import DATA_DIR
from market_windows import completed_prices
from pipeline_io import write_csv
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================


NARRATIVES_FILE = DATA_DIR / "validated_narratives_v4.csv"
ARTICLES_FILE = DATA_DIR / "validated_articles_v4.csv"
PRICES_FILE = DATA_DIR / "market_prices.csv"

OUTPUT_FILE = DATA_DIR / "event_impact_report.csv"

BASELINE_OBSERVATIONS = 20
POST_EVENT_OBSERVATIONS = 7

MIN_VOLATILITY_OBSERVATIONS = 10

BENCHMARK_ASSET = "SP500"

HORIZONS = {
    "1d": 1,
    "3d": 3,
    "7d": 7,
}

CRYPTO_ASSETS = {
    "BTC",
    "ETH",
    "SOL",
    "DOGE",
    "XRP",
}

# New York exchange timezone.
STOCK_TIMEZONE = "America/New_York"

# Regular US equity trading hours.
MARKET_OPEN = (9, 30)
MARKET_CLOSE = (16, 0)


# ============================================================
# GENERAL HELPERS
# ============================================================

def parse_assets(value):

    if pd.isna(value):
        return []

    candidates = re.split(
        r"[,;|/\s]+",
        str(value).upper()
    )

    return [
        item.strip()
        for item in candidates
        if item.strip()
    ]


def to_bool(value):

    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def numeric_value(value):

    return pd.to_numeric(
        pd.Series([value]),
        errors="coerce"
    ).iloc[0]


def safe_pct_change(current, baseline):

    if pd.isna(current) or pd.isna(baseline):
        return np.nan

    if baseline == 0:
        return np.nan

    return ((current / baseline) - 1) * 100


def safe_mean(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if len(values) == 0:
        return np.nan

    return float(values.mean())


def safe_std(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if len(values) < 2:
        return np.nan

    return float(values.std())


def standardised_reaction(return_pct, daily_volatility, observations):

    """
    Standardises a cumulative return against expected movement
    based on pre-event daily volatility.

    This is a descriptive volatility-adjusted measure,
    not a statistical significance test.
    """

    if pd.isna(return_pct):
        return np.nan

    if pd.isna(daily_volatility):
        return np.nan

    if daily_volatility <= 0 or observations <= 0:
        return np.nan

    expected_volatility = (
        daily_volatility * np.sqrt(observations)
    )

    if expected_volatility == 0:
        return np.nan

    return return_pct / expected_volatility


def get_volatility_adjusted_band(value):

    if pd.isna(value):
        return "Insufficient volatility data"

    absolute_value = abs(value)

    if absolute_value >= 2:
        return "High volatility-adjusted reaction"

    if absolute_value >= 1:
        return "Moderate volatility-adjusted reaction"

    return "Low volatility-adjusted reaction"


def initialise_result_columns(result):

    columns = [

        # Event timing
        "market_event_date",
        "baseline_date",
        "event_observation_method",
        "event_timing_category",

        # Asset prices
        "baseline_close",
        "event_close",

        # Raw event returns
        "event_day_return_pct",

        # Benchmark returns
        "benchmark_applied",
        "benchmark_status",
        "benchmark_event_day_return_pct",
        "excess_event_day_return_pct",

        # Post-event raw returns
        "post_event_return_1obs_pct",
        "post_event_return_3obs_pct",
        "post_event_return_7obs_pct",

        # Compatibility columns
        "return_1d",
        "return_3d",
        "return_7d",

        # Benchmark-adjusted post-event returns
        "benchmark_post_event_return_1obs_pct",
        "benchmark_post_event_return_3obs_pct",
        "benchmark_post_event_return_7obs_pct",

        "excess_return_1obs_pct",
        "excess_return_3obs_pct",
        "excess_return_7obs_pct",

        # Observation counts
        "observations_available_1d",
        "observations_available_3d",
        "observations_available_7d",
        "pre_event_observations",
        "post_event_observations",

        # Volume
        "baseline_average_volume",
        "post_event_average_volume_3obs",
        "post_event_average_volume_7obs",
        "volume_change_3obs_pct",
        "volume_change_7obs_pct",

        # Price range
        "baseline_average_range_pct",
        "post_event_average_range_3obs",
        "post_event_average_range_7obs",
        "range_change_3obs_pct",
        "range_change_7obs_pct",

        # Volatility
        "baseline_return_volatility",
        "post_return_volatility_3obs",
        "post_return_volatility_7obs",

        # Volatility-adjusted reactions
        "event_day_volatility_adjusted",
        "volatility_adjusted_return_1obs",
        "volatility_adjusted_return_3obs",
        "volatility_adjusted_return_7obs",
        "volatility_adjusted_reaction_band",

        # Sentiment
        "sentiment_return_alignment_3obs",

        # Classification
        "impact_classification",
        "impact_status",
    ]

    for column in columns:
        result[column] = np.nan

    return result


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\n[1/7] Loading datasets...")

    required_files = [
        NARRATIVES_FILE,
        ARTICLES_FILE,
        PRICES_FILE,
    ]

    for file in required_files:

        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    narratives = pd.read_csv(NARRATIVES_FILE)
    articles = pd.read_csv(ARTICLES_FILE)
    prices = pd.read_csv(PRICES_FILE)

    required_article_columns = {
        "narrative_id",
        "published_at",
        "assets",
        "sentiment_score",
        "article_counted",
    }

    missing = required_article_columns - set(articles.columns)

    if missing:
        raise ValueError(
            f"Missing article columns: {sorted(missing)}"
        )

    required_price_columns = {
        "Date",
        "Close",
        "Volume",
        "asset",
    }

    missing = required_price_columns - set(prices.columns)

    if missing:
        raise ValueError(
            f"Missing price columns: {sorted(missing)}"
        )

    required_narrative_columns = {
        "narrative_id",
        "narrative",
        "total_score",
        "classification",
    }

    missing = required_narrative_columns - set(narratives.columns)

    if missing:
        raise ValueError(
            f"Missing narrative columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # DATETIME CONVERSION
    # --------------------------------------------------------

    articles["published_at"] = pd.to_datetime(
        articles["published_at"],
        utc=True,
        errors="coerce"
    )

    prices["Date"] = pd.to_datetime(
        prices["Date"],
        utc=True,
        errors="coerce"
    )

    # --------------------------------------------------------
    # NUMERIC CONVERSION
    # --------------------------------------------------------

    articles["sentiment_score"] = pd.to_numeric(
        articles["sentiment_score"],
        errors="coerce"
    )

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "daily_return",
        "daily_range_pct",
    ]

    for column in numeric_columns:

        if column in prices.columns:

            prices[column] = pd.to_numeric(
                prices[column],
                errors="coerce"
            )

    articles["article_counted"] = (
        articles["article_counted"].apply(to_bool)
    )

    # --------------------------------------------------------
    # ASSET NORMALISATION
    # --------------------------------------------------------

    prices["asset"] = (
        prices["asset"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    if "data_type" not in prices.columns:

        prices["data_type"] = "asset"

        prices.loc[
            prices["asset"] == BENCHMARK_ASSET,
            "data_type"
        ] = "benchmark"

    prices["data_type"] = (
        prices["data_type"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    prices = prices.dropna(
        subset=["Date", "Close", "asset"]
    )

    prices = completed_prices(prices, PRICES_FILE)
    prices = prices.sort_values(
        ["asset", "Date"]
    ).reset_index(drop=True)

    prices = prices.drop_duplicates(
        subset=["asset", "Date"],
        keep="last"
    ).reset_index(drop=True)

    # Ensure daily returns exist.
    if "daily_return" not in prices.columns:

        prices["daily_return"] = (
            prices.groupby("asset")["Close"]
            .pct_change() * 100
        )

    # Ensure daily range exists.
    if "daily_range_pct" not in prices.columns:

        prices["daily_range_pct"] = np.nan

    print(f"Narratives loaded: {len(narratives)}")
    print(f"Articles loaded: {len(articles)}")
    print(f"Price observations loaded: {len(prices)}")

    print(
        f"Benchmark available: "
        f"{BENCHMARK_ASSET in set(prices['asset'])}"
    )

    return narratives, articles, prices


# ============================================================
# PREPARE VALIDATED EVENTS
# ============================================================

def prepare_events(narratives, articles, prices):

    print("\n[2/7] Preparing validated events...")

    valid_ids = set(
        narratives["narrative_id"]
        .dropna()
        .astype(str)
    )

    articles["narrative_id"] = (
        articles["narrative_id"].astype(str)
    )

    articles = articles[
        articles["narrative_id"].isin(valid_ids)
    ].copy()

    articles = articles[
        articles["published_at"].notna()
    ].copy()

    articles = articles[
        articles["article_counted"]
    ].copy()

    available_assets = set(
        prices.loc[
            prices["data_type"] == "asset",
            "asset"
        ].unique()
    )

    articles["asset_list"] = (
        articles["assets"].apply(parse_assets)
    )

    expanded = articles.explode("asset_list")

    expanded = expanded.rename(
        columns={"asset_list": "asset"}
    )

    expanded["asset"] = (
        expanded["asset"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    expanded = expanded[
        expanded["asset"].isin(available_assets)
    ].copy()

    print(f"Validated narratives: {len(valid_ids)}")
    print(f"Counted article-asset records: {len(expanded)}")
    print(f"Available event assets: {len(available_assets)}")

    return expanded


# ============================================================
# EVENT METADATA
# ============================================================

def build_event_metadata(narratives):

    metadata = {}

    for _, row in narratives.iterrows():

        narrative_id = str(row["narrative_id"])

        metadata[narrative_id] = {

            "narrative": row.get(
                "narrative", ""
            ),

            "event_score": numeric_value(
                row.get("total_score", np.nan)
            ),

            "event_classification": row.get(
                "classification", ""
            ),

            "validation_reasons": row.get(
                "validation_reasons", ""
            ),

            "article_count": row.get(
                "article_count", np.nan
            ),

            "publisher_count": row.get(
                "publisher_count", np.nan
            ),

            "editorial_publisher_count": row.get(
                "editorial_publisher_count", np.nan
            ),

            "wire_service_count": row.get(
                "wire_service_count", np.nan
            ),

            "corporate_source_count": row.get(
                "corporate_source_count", np.nan
            ),

            "average_event_sentiment": numeric_value(
                row.get("average_sentiment", np.nan)
            ),

            "commentary_ratio": numeric_value(
                row.get("commentary_ratio", np.nan)
            ),

            "specific_event_ratio": numeric_value(
                row.get("specific_event_ratio", np.nan)
            ),
        }

    return metadata


# ============================================================
# EVENT TIMING
# ============================================================

def select_event_position(
    asset,
    event_timestamp,
    asset_prices
):

    dates = asset_prices["calendar_date"]

    # --------------------------------------------------------
    # CRYPTO TIMING
    # --------------------------------------------------------

    if asset in CRYPTO_ASSETS:

        event_date = event_timestamp.normalize()

        # Use the first UTC daily observation strictly AFTER
        # the publication date. This avoids using a daily bar
        # that may contain price movement before publication.

        positions = np.where(
            dates.values > event_date.to_datetime64()
        )[0]

        return (
            int(positions[0]) if len(positions) else None,
            "Crypto: next UTC daily observation after publication date",
            "Next UTC daily session"
        )

    # --------------------------------------------------------
    # US STOCK TIMING
    # --------------------------------------------------------

    local_timestamp = event_timestamp.tz_convert(
        STOCK_TIMEZONE
    )

    local_date = pd.Timestamp(
        local_timestamp.date()
    )

    local_time = (
        local_timestamp.hour,
        local_timestamp.minute
    )

    weekday = local_timestamp.weekday()

    # Weekend publication.
    if weekday >= 5:

        positions = np.where(
            dates.values >= local_date.to_datetime64()
        )[0]

        return (
            int(positions[0]) if len(positions) else None,
            "Stock: first available session after weekend publication",
            "Weekend publication"
        )

    # Before regular market open.
    if local_time < MARKET_OPEN:

        positions = np.where(
            dates.values >= local_date.to_datetime64()
        )[0]

        return (
            int(positions[0]) if len(positions) else None,
            "Stock: same-day session where available for pre-market news",
            "Pre-market"
        )

    # During regular market hours.
    if local_time < MARKET_CLOSE:

        positions = np.where(
            dates.values > local_date.to_datetime64()
        )[0]

        return (
            int(positions[0]) if len(positions) else None,
            "Stock: next session after during-market publication",
            "During-market publication; next-session measurement"
        )

    # After regular market close.
    positions = np.where(
        dates.values > local_date.to_datetime64()
    )[0]

    return (
        int(positions[0]) if len(positions) else None,
        "Stock: next available session after market close",
        "After-market"


    )


# ============================================================
# BENCHMARK LOOKUP
# ============================================================

def build_benchmark_lookup(prices):

    benchmark_prices = prices[
        prices["asset"] == BENCHMARK_ASSET
    ].copy()

    if benchmark_prices.empty:

        print(
            "\nWARNING: S&P 500 benchmark missing. "
            "Benchmark-adjusted returns will be unavailable."
        )

        return {}

    benchmark_prices["calendar_date"] = (
        benchmark_prices["Date"].dt.normalize()
    )

    lookup = {}

    for _, row in benchmark_prices.iterrows():

        lookup[row["calendar_date"]] = row["Close"]

    return lookup


def get_benchmark_return(
    benchmark_lookup,
    start_date,
    end_date
):

    if not benchmark_lookup:
        return np.nan

    start_date = pd.Timestamp(start_date).normalize()
    end_date = pd.Timestamp(end_date).normalize()

    start_close = benchmark_lookup.get(start_date)
    end_close = benchmark_lookup.get(end_date)

    if start_close is None or end_close is None:
        return np.nan

    return safe_pct_change(
        end_close,
        start_close
    )


# ============================================================
# MARKET REACTION CALCULATIONS
# ============================================================

def calculate_event_impact(
    narrative_id,
    asset,
    event_articles,
    asset_prices,
    metadata,
    benchmark_lookup
):

    result = {
        "narrative_id": narrative_id,
        "asset": asset,
    }

    result = initialise_result_columns(result)

    event_info = metadata.get(
        narrative_id, {}
    )

    # --------------------------------------------------------
    # VALIDATION INFORMATION
    # --------------------------------------------------------

    metadata_fields = [
        "narrative",
        "event_score",
        "event_classification",
        "validation_reasons",
        "article_count",
        "publisher_count",
        "editorial_publisher_count",
        "wire_service_count",
        "corporate_source_count",
        "average_event_sentiment",
        "commentary_ratio",
        "specific_event_ratio",
    ]

    for field in metadata_fields:

        result[field] = event_info.get(
            field, np.nan
        )

    # --------------------------------------------------------
    # EVENT INFORMATION
    # --------------------------------------------------------

    event_articles = event_articles.sort_values(
        "published_at"
    )

    event_timestamp = event_articles.iloc[0]["published_at"]

    event_date = event_timestamp.normalize()

    result["first_article_published_at"] = event_timestamp
    result["event_date_utc"] = event_date

    result["counted_asset_articles"] = len(
        event_articles
    )

    result["average_sentiment"] = safe_mean(
        event_articles["sentiment_score"]
    )

    result["positive_articles"] = int(
        (event_articles["sentiment_score"] > 0).sum()
    )

    result["negative_articles"] = int(
        (event_articles["sentiment_score"] < 0).sum()
    )

    result["neutral_articles"] = int(
        (event_articles["sentiment_score"] == 0).sum()
    )

    # --------------------------------------------------------
    # PRICE DATA
    # --------------------------------------------------------

    asset_prices = asset_prices.sort_values(
        "Date"
    ).reset_index(drop=True).copy()

    asset_prices["calendar_date"] = (
        asset_prices["Date"].dt.normalize()
    )

    (
        event_position,
        selection_method,
        timing_category
    ) = select_event_position(
        asset,
        event_timestamp,
        asset_prices
    )

    result["event_observation_method"] = selection_method
    result["event_timing_category"] = timing_category

    # S&P 500 is only used for tracked US stocks.
    is_stock = asset not in CRYPTO_ASSETS

    result["benchmark_applied"] = bool(is_stock)

    if is_stock:

        result["benchmark_status"] = (
            "S&P 500 benchmark comparison pending"
            if benchmark_lookup
            else "S&P 500 benchmark unavailable"
        )

    else:

        result["benchmark_status"] = (
            "Not applicable: cryptocurrency"
        )

    if event_position is None:

        result["impact_status"] = (
            "No market observation after event"
        )

        result["impact_classification"] = (
            "Insufficient observations"
        )

        return result

    if event_position == 0:

        result["impact_status"] = (
            "Insufficient pre-event price history"
        )

        result["impact_classification"] = (
            "Insufficient observations"
        )

        return result

    baseline_position = event_position - 1

    baseline_row = asset_prices.iloc[
        baseline_position
    ]

    event_row = asset_prices.iloc[
        event_position
    ]

    baseline_close = baseline_row["Close"]
    event_close = event_row["Close"]

    baseline_date = baseline_row["calendar_date"]
    market_event_date = event_row["calendar_date"]

    result["market_event_date"] = event_row["Date"]
    result["baseline_date"] = baseline_row["Date"]

    result["baseline_close"] = baseline_close
    result["event_close"] = event_close

    # --------------------------------------------------------
    # EVENT-DAY RETURN
    # --------------------------------------------------------

    event_day_return = safe_pct_change(
        event_close,
        baseline_close
    )

    result["event_day_return_pct"] = event_day_return

    # --------------------------------------------------------
    # BENCHMARK EVENT-DAY RETURN
    # --------------------------------------------------------

    if is_stock and benchmark_lookup:

        benchmark_event_return = get_benchmark_return(
            benchmark_lookup,
            baseline_date,
            market_event_date
        )

        result["benchmark_event_day_return_pct"] = (
            benchmark_event_return
        )

        if (
            pd.notna(event_day_return)
            and pd.notna(benchmark_event_return)
        ):

            result["excess_event_day_return_pct"] = (
                event_day_return - benchmark_event_return
            )

            result["benchmark_status"] = (
                "S&P 500 comparison available"
            )

        else:

            result["benchmark_status"] = (
                "S&P 500 date match unavailable"
            )

    # --------------------------------------------------------
    # POST-EVENT RETURNS
    # --------------------------------------------------------

    post_prices = asset_prices.iloc[
        event_position + 1:
        event_position + 1 + POST_EVENT_OBSERVATIONS
    ].copy()

    result["post_event_observations"] = len(
        post_prices
    )

    post_return_values = {}

    for label, observation_count in HORIZONS.items():

        available = min(
            len(post_prices),
            observation_count
        )

        result[f"observations_available_{label}"] = available

        if available < observation_count:

            post_return = np.nan
            target_date = None

        else:

            target_row = post_prices.iloc[
                observation_count - 1
            ]

            post_return = safe_pct_change(
                target_row["Close"],
                event_close
            )

            target_date = target_row["calendar_date"]

        result[
            f"post_event_return_{observation_count}obs_pct"
        ] = post_return

        post_return_values[observation_count] = (
            post_return,
            target_date
        )

    # Compatibility columns.
    result["return_1d"] = result[
        "post_event_return_1obs_pct"
    ]

    result["return_3d"] = result[
        "post_event_return_3obs_pct"
    ]

    result["return_7d"] = result[
        "post_event_return_7obs_pct"
    ]

    # --------------------------------------------------------
    # BENCHMARK-ADJUSTED POST-EVENT RETURNS
    # --------------------------------------------------------

    for observation_count in [1, 3, 7]:

        raw_return, target_date = post_return_values[
            observation_count
        ]

        label = f"{observation_count}obs"

        if (
            is_stock
            and benchmark_lookup
            and pd.notna(raw_return)
            and target_date is not None
        ):

            benchmark_return = get_benchmark_return(
                benchmark_lookup,
                market_event_date,
                target_date
            )

            result[
                f"benchmark_post_event_return_{label}_pct"
            ] = benchmark_return

            if pd.notna(benchmark_return):

                result[
                    f"excess_return_{observation_count}obs_pct"
                ] = raw_return - benchmark_return

    # --------------------------------------------------------
    # PRE-EVENT WINDOW
    # --------------------------------------------------------

    pre_start = max(
        0,
        event_position - BASELINE_OBSERVATIONS
    )

    pre_event = asset_prices.iloc[
        pre_start:event_position
    ].copy()

    result["pre_event_observations"] = len(
        pre_event
    )

    # --------------------------------------------------------
    # VOLUME ANALYSIS
    # --------------------------------------------------------

    baseline_volume = safe_mean(
        pre_event["Volume"]
    )

    result["baseline_average_volume"] = baseline_volume

    if len(post_prices) >= 3:

        post_volume_3 = safe_mean(
            post_prices.head(3)["Volume"]
        )

        result["post_event_average_volume_3obs"] = (
            post_volume_3
        )

        result["volume_change_3obs_pct"] = safe_pct_change(
            post_volume_3,
            baseline_volume
        )

    if len(post_prices) >= 7:

        post_volume_7 = safe_mean(
            post_prices.head(7)["Volume"]
        )

        result["post_event_average_volume_7obs"] = (
            post_volume_7
        )

        result["volume_change_7obs_pct"] = safe_pct_change(
            post_volume_7,
            baseline_volume
        )

    # --------------------------------------------------------
    # PRICE RANGE ANALYSIS
    # --------------------------------------------------------

    pre_range = safe_mean(
        pre_event["daily_range_pct"]
    )

    result["baseline_average_range_pct"] = pre_range

    if len(post_prices) >= 3:

        post_range_3 = safe_mean(
            post_prices.head(3)["daily_range_pct"]
        )

        result["post_event_average_range_3obs"] = (
            post_range_3
        )

        result["range_change_3obs_pct"] = safe_pct_change(
            post_range_3,
            pre_range
        )

    if len(post_prices) >= 7:

        post_range_7 = safe_mean(
            post_prices.head(7)["daily_range_pct"]
        )

        result["post_event_average_range_7obs"] = (
            post_range_7
        )

        result["range_change_7obs_pct"] = safe_pct_change(
            post_range_7,
            pre_range
        )

    # --------------------------------------------------------
    # VOLATILITY ANALYSIS
    # --------------------------------------------------------

    baseline_volatility = safe_std(
        pre_event["daily_return"]
    )

    result["baseline_return_volatility"] = (
        baseline_volatility
    )

    if len(pre_event) < MIN_VOLATILITY_OBSERVATIONS:

        baseline_volatility = np.nan

    if len(post_prices) >= 3:

        result["post_return_volatility_3obs"] = safe_std(
            post_prices.head(3)["daily_return"]
        )

    if len(post_prices) >= 7:

        result["post_return_volatility_7obs"] = safe_std(
            post_prices.head(7)["daily_return"]
        )

    # --------------------------------------------------------
    # VOLATILITY-ADJUSTED EVENT REACTION
    # --------------------------------------------------------

    result["event_day_volatility_adjusted"] = (
        standardised_reaction(
            event_day_return,
            baseline_volatility,
            1
        )
    )

    for observation_count in [1, 3, 7]:

        raw_return, _ = post_return_values[
            observation_count
        ]

        adjusted_return = standardised_reaction(
            raw_return,
            baseline_volatility,
            observation_count
        )

        result[
            f"volatility_adjusted_return_{observation_count}obs"
        ] = adjusted_return

    result["volatility_adjusted_reaction_band"] = (
        get_volatility_adjusted_band(
            result["volatility_adjusted_return_3obs"]
        )
    )

    # --------------------------------------------------------
    # SENTIMENT / PRICE ALIGNMENT
    # --------------------------------------------------------

    sentiment = result["average_sentiment"]

    return_3d = result["return_3d"]

    if pd.notna(sentiment) and pd.notna(return_3d):

        if sentiment > 0 and return_3d > 0:

            alignment = (
                "Positive sentiment / positive post-event return"
            )

        elif sentiment < 0 and return_3d < 0:

            alignment = (
                "Negative sentiment / negative post-event return"
            )

        elif sentiment == 0 or return_3d == 0:

            alignment = "Neutral or flat"

        else:

            alignment = "Sentiment / post-event return divergence"

    else:

        alignment = "Insufficient data"

    result["sentiment_return_alignment_3obs"] = alignment

    # --------------------------------------------------------
    # MARKET IMPACT CLASSIFICATION
    # --------------------------------------------------------

    if pd.isna(return_3d):

        impact_class = "Insufficient observations"

    else:

        absolute_return = abs(return_3d)

        volume_change = result["volume_change_3obs_pct"]
        range_change = result["range_change_3obs_pct"]

        volume_elevated = (
            pd.notna(volume_change)
            and volume_change >= 20
        )

        range_elevated = (
            pd.notna(range_change)
            and range_change >= 15
        )

        # Retain the original raw-return-based impact
        # classification for compatibility with V2.

        if absolute_return >= 5 and (
            volume_elevated or range_elevated
        ):

            impact_class = "High observed reaction"

        elif absolute_return >= 2 or (
            volume_elevated and range_elevated
        ):

            impact_class = "Moderate observed reaction"

        elif absolute_return < 2:

            impact_class = "Low observed reaction"

        else:

            impact_class = "Unclear"

    result["impact_classification"] = impact_class

    # --------------------------------------------------------
    # DATA COMPLETENESS
    # --------------------------------------------------------

    if len(post_prices) >= 7:

        result["impact_status"] = "Complete"

    elif len(post_prices) >= 3:

        result["impact_status"] = (
            "Partial: 3 observations available"
        )

    elif len(post_prices) > 0:

        result["impact_status"] = (
            "Partial: fewer than 3 observations"
        )

    else:

        result["impact_status"] = "Event observation only"

    return result


# ============================================================
# MAIN ENGINE
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("              EVENT IMPACT ANALYSIS ENGINE V3")
    print("=" * 70)

    narratives, articles, prices = load_data()

    expanded_articles = prepare_events(
        narratives,
        articles,
        prices
    )

    metadata = build_event_metadata(
        narratives
    )

    print("\n[3/7] Preparing benchmark data...")

    benchmark_lookup = build_benchmark_lookup(
        prices
    )

    print(
        f"S&P 500 observations available: "
        f"{len(benchmark_lookup)}"
    )

    print("\n[4/7] Grouping events by asset...")

    price_groups = {
        asset: group.copy().reset_index(drop=True)
        for asset, group in prices[
            prices["data_type"] == "asset"
        ].groupby("asset")
    }

    grouped_articles = expanded_articles.groupby(
        ["narrative_id", "asset"],
        dropna=True
    )

    print(
        f"Event-asset combinations: {len(grouped_articles)}"
    )

    print("\n[5/7] Calculating market reactions...")

    results = []

    for (narrative_id, asset), group in grouped_articles:

        if asset not in price_groups:
            continue

        result = calculate_event_impact(
            narrative_id=str(narrative_id),
            asset=asset,
            event_articles=group,
            asset_prices=price_groups[asset],
            metadata=metadata,
            benchmark_lookup=benchmark_lookup
        )

        results.append(result)

    if not results:

        print("\nNo event-asset combinations found.")
        return

    report = pd.DataFrame(results)

    print("\n[6/7] Preparing impact report...")

    # --------------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------------

    report["event_score"] = pd.to_numeric(
        report["event_score"],
        errors="coerce"
    )

    report["return_3d"] = pd.to_numeric(
        report["return_3d"],
        errors="coerce"
    )

    report["event_score_missing"] = (
        report["event_score"].isna()
    )

    # --------------------------------------------------------
    # EVENT CREDIBILITY
    # --------------------------------------------------------

    report["event_credibility_band"] = np.select(
        [
            report["event_score"] >= 80,
            report["event_score"] >= 65,
            report["event_score"] >= 50,
            report["event_score"] < 50,
        ],
        [
            "High credibility score",
            "Promising credibility score",
            "Needs review",
            "Low credibility score",
        ],
        default="Unscored"
    )

    # --------------------------------------------------------
    # BENCHMARK SUMMARY
    # --------------------------------------------------------

    report["excess_return_3obs_pct"] = pd.to_numeric(
        report["excess_return_3obs_pct"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # SORTING
    # --------------------------------------------------------

    report["_absolute_return"] = (
        report["return_3d"].abs()
    )

    report = report.sort_values(
        [
            "event_score",
            "_absolute_return",
        ],
        ascending=[
            False,
            False,
        ],
        na_position="last"
    )

    report = report.drop(
        columns=["_absolute_return"]
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    write_csv(report, OUTPUT_FILE)

    print("\n[7/7] Generating summary...")

    print("\n" + "=" * 70)
    print("              EVENT IMPACT ANALYSIS V3 COMPLETED")
    print("=" * 70)

    print(
        f"\nEvents analysed: {report['narrative_id'].nunique()}"
    )

    print(
        f"Event-asset records: {len(report)}"
    )

    print(
        f"Missing validation scores: "
        f"{report['event_score_missing'].sum()}"
    )

    print("\nEvent credibility:")

    print(
        report["event_credibility_band"]
        .value_counts()
        .to_string()
    )

    print("\nRaw post-event market impact:")

    print(
        report["impact_classification"]
        .value_counts()
        .to_string()
    )

    print("\nVolatility-adjusted reaction:")

    print(
        report["volatility_adjusted_reaction_band"]
        .value_counts()
        .to_string()
    )

    print("\nBenchmark comparison status:")

    print(
        report["benchmark_status"]
        .value_counts()
        .to_string()
    )

    print("\nImpact data completeness:")

    print(
        report["impact_status"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # TOP EVENTS
    # --------------------------------------------------------

    print(
        "\nTop events by validation score and raw market reaction:"
    )

    display_columns = [
        "asset",
        "narrative",
        "event_score",
        "event_classification",
        "event_day_return_pct",
        "return_1d",
        "return_3d",
        "return_7d",
        "excess_return_3obs_pct",
        "volatility_adjusted_return_3obs",
        "impact_classification",
    ]

    display_columns = [
        column
        for column in display_columns
        if column in report.columns
    ]

    print(
        report[display_columns]
        .head(15)
        .to_string(index=False)
    )

    print(f"\nSaved report: {OUTPUT_FILE}")

    # --------------------------------------------------------
    # METHODOLOGY
    # --------------------------------------------------------

    print("\nMETHODOLOGY:")

    print(
        "- Event-day returns measure baseline close to event-session close."
    )

    print(
        "- Post-event returns start from event-session close."
    )

    print(
        "- Post-event 1, 3 and 7 observations exclude the event session."
    )

    print(
        "- US stock timestamps are converted to New York local time."
    )

    print(
        "- Pre-market stock news uses the same session where available."
    )

    print(
        "- During-market and after-market stock news uses the next session."
    )

    print(
        "- Crypto uses the next UTC daily observation after publication date."
    )

    print(
        "- US stock excess returns subtract the S&P 500 return "
        "over matching observation dates."
    )

    print(
        "- S&P 500 comparisons are not applied to cryptocurrencies."
    )

    print(
        "- Volatility-adjusted returns divide cumulative returns "
        "by pre-event daily volatility scaled by the square root "
        "of the observation horizon."
    )

    print(
        "- Volatility-adjusted measures are descriptive, "
        "not statistical significance tests."
    )

    print(
        "- Volume and range compare post-event observations "
        "against the preceding 20 observations."
    )

    print(
        "- Raw impact classification is retained for compatibility."
    )

    print(
        "- Event credibility and observed market reaction remain separate."
    )

    print(
        "- Daily bars cannot isolate exact intraday price reactions."
    )

    print(
        "- Observed market reactions do not establish causation."
    )

    print("\n" + "=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning
    )

    main()

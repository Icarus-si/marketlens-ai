
from pathlib import Path

import numpy as np
from config import DATA_DIR
from market_windows import completed_prices, verified_windows
from pipeline_io import write_csv
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT_FILE = DATA_DIR / "event_impact_report.csv"
OUTPUT_FILE = DATA_DIR / "event_intelligence_ranking.csv"

# Composite weights
WEIGHTS = {
    "credibility": 50,
    "source_strength": 15,
    "market_reaction": 25,
    "sentiment_alignment": 10,
}

MAX_PUBLISHERS = 10
MAX_VOLATILITY_ADJUSTED_RETURN = 3.0
MAX_RETURN_PCT = 5.0
MAX_ACTIVITY_INCREASE_PCT = 100.0

MIN_POST_EVENT_OBSERVATIONS = 3


# ============================================================
# HELPERS
# ============================================================

def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def bounded_score(value, maximum):
    if pd.isna(value):
        return np.nan

    return float(
        np.clip(abs(float(value)) / maximum * 100, 0, 100)
    )


def available_mean(values):
    values = [
        value for value in values
        if pd.notna(value)
    ]

    return float(np.mean(values)) if values else np.nan


def parse_boolean(series):
    return (
        series.astype(str)
        .str.lower()
        .str.strip()
        .isin(["true", "1", "yes"])
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\n[1/7] Loading event impact report...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)
    price_file = DATA_DIR / "market_prices.csv"
    prices = completed_prices(pd.read_csv(price_file), price_file)
    if len(verified_windows(df, prices)) != len(df):
        raise ValueError("Impact report includes unverified bars. Rebuild event impact before ranking.")

    required = [
        "asset",
        "narrative",
        "event_score",
        "editorial_publisher_count",
        "wire_service_count",
        "return_3d",
        "excess_return_3obs_pct",
        "volatility_adjusted_return_3obs",
        "sentiment_return_alignment_3obs",
        "impact_status",
        "observations_available_3d",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    numeric_columns = [
        "event_score",
        "editorial_publisher_count",
        "wire_service_count",
        "return_3d",
        "excess_return_3obs_pct",
        "volatility_adjusted_return_3obs",
        "volume_change_3obs_pct",
        "range_change_3obs_pct",
        "observations_available_3d",
        "average_sentiment",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = numeric(df[column])

    df["asset"] = (
        df["asset"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    if "benchmark_applied" in df.columns:
        df["benchmark_applied_bool"] = parse_boolean(
            df["benchmark_applied"]
        )
    else:
        df["benchmark_applied_bool"] = False

    print(f"Records loaded: {len(df)}")
    print(f"Unique narratives: {df['narrative'].nunique()}")
    print(f"Assets: {df['asset'].nunique()}")

    return df


# ============================================================
# CREDIBILITY
# ============================================================

def calculate_credibility(df):

    print("\n[2/7] Calculating event credibility...")

    df["ranking_credibility_score"] = (
        df["event_score"].clip(0, 100)
    )

    return df


# ============================================================
# SOURCE STRENGTH
# ============================================================

def calculate_source_strength(df):

    print("\n[3/7] Evaluating source strength...")

    publisher_score = (
        df["editorial_publisher_count"]
        .clip(lower=0, upper=MAX_PUBLISHERS)
        / MAX_PUBLISHERS
    ) * 100

    wire_score = pd.Series(
        np.where(
            df["wire_service_count"].notna(),
            np.where(df["wire_service_count"] > 0, 100, 0),
            np.nan
        ),
        index=df.index,
        dtype=float
    )

    df["source_diversity_score"] = publisher_score
    df["wire_service_score"] = wire_score

    df["ranking_source_strength_score"] = [
        available_mean([publisher, wire])
        for publisher, wire in zip(
            publisher_score,
            wire_score
        )
    ]

    return df


# ============================================================
# MARKET REACTION
# ============================================================

def calculate_market_reaction(df):

    print("\n[4/7] Measuring market reaction...")

    # Require at least three post-event observations.
    # Event-day-only data must not be mistaken for a
    # measured post-event reaction.

    enough_observations = (
        df["observations_available_3d"].fillna(0)
        >= MIN_POST_EVENT_OBSERVATIONS
    )

    df["market_observations_sufficient"] = (
        enough_observations
    )

    # --------------------------------------------------------
    # SELECT APPROPRIATE RETURN
    # --------------------------------------------------------

    # Stocks: use S&P 500-adjusted excess returns.
    # Crypto: use raw returns because S&P 500 comparison
    # is not applicable.

    selected_returns = []

    for _, row in df.iterrows():

        if not row["market_observations_sufficient"]:
            selected_returns.append(np.nan)
            continue

        if row["benchmark_applied_bool"]:
            selected_returns.append(
                row["excess_return_3obs_pct"]
            )
        else:
            selected_returns.append(
                row["return_3d"]
            )

    df["ranking_market_return_pct"] = selected_returns

    # --------------------------------------------------------
    # RETURN MAGNITUDE
    # --------------------------------------------------------

    df["market_return_magnitude_score"] = (
        df["ranking_market_return_pct"].apply(
            lambda value: bounded_score(
                value,
                MAX_RETURN_PCT
            )
        )
    )

    # --------------------------------------------------------
    # VOLATILITY-ADJUSTED MOVEMENT
    # --------------------------------------------------------

    df["volatility_reaction_score"] = (
        df["volatility_adjusted_return_3obs"].where(
            enough_observations
        ).apply(
            lambda value: bounded_score(
                value,
                MAX_VOLATILITY_ADJUSTED_RETURN
            )
        )
    )

    # --------------------------------------------------------
    # MARKET ACTIVITY
    # --------------------------------------------------------

    volume_score = (
        df["volume_change_3obs_pct"]
        .clip(lower=0, upper=MAX_ACTIVITY_INCREASE_PCT)
        / MAX_ACTIVITY_INCREASE_PCT
    ) * 100

    range_score = (
        df["range_change_3obs_pct"]
        .clip(lower=0, upper=MAX_ACTIVITY_INCREASE_PCT)
        / MAX_ACTIVITY_INCREASE_PCT
    ) * 100

    volume_score = volume_score.where(enough_observations)
    range_score = range_score.where(enough_observations)

    df["market_activity_score"] = [
        available_mean([volume, daily_range])
        for volume, daily_range in zip(
            volume_score,
            range_score
        )
    ]

    # --------------------------------------------------------
    # COMBINED REACTION SCORE
    # --------------------------------------------------------

    # Volatility-adjusted movement: 50%
    # Return magnitude: 35%
    # Market activity: 15%

    reaction_scores = []

    for _, row in df.iterrows():

        components = [
            (row["volatility_reaction_score"], 0.50),
            (row["market_return_magnitude_score"], 0.35),
            (row["market_activity_score"], 0.15),
        ]

        available = [
            (value, weight)
            for value, weight in components
            if pd.notna(value)
        ]

        if not available:
            reaction_scores.append(np.nan)
            continue

        score = sum(
            value * weight
            for value, weight in available
        )

        weight_total = sum(
            weight for _, weight in available
        )

        reaction_scores.append(
            score / weight_total
        )

    df["ranking_market_reaction_score"] = reaction_scores

    # How much of the market-reaction calculation was available?

    df["market_component_coverage_pct"] = [
        sum(weight for value, weight in components if pd.notna(value))
        / sum(weight for _, weight in components)
        * 100
        for components in [
            [
                (row["volatility_reaction_score"], 0.50),
                (row["market_return_magnitude_score"], 0.35),
                (row["market_activity_score"], 0.15),
            ]
            for _, row in df.iterrows()
        ]
    ]

    return df


# ============================================================
# SENTIMENT ALIGNMENT
# ============================================================

def calculate_sentiment_alignment(df):

    print("\n[5/7] Evaluating sentiment alignment...")

    # Explicit mapping of the exact source categories.
    # Insufficient data is deliberately excluded.

    alignment_mapping = {
        "Positive sentiment / positive post-event return": 100,
        "Negative sentiment / negative post-event return": 100,
        "Neutral or flat": 50,
        "Sentiment / post-event return divergence": 0,
        "Insufficient data": np.nan,
    }

    df["ranking_sentiment_alignment_score"] = (
        df["sentiment_return_alignment_3obs"]
        .map(alignment_mapping)
    )

    return df


# ============================================================
# COMPOSITE INTELLIGENCE SCORE
# ============================================================

def calculate_intelligence_score(df):

    print("\n[6/7] Calculating intelligence scores...")

    components = {
        "credibility": "ranking_credibility_score",
        "source_strength": "ranking_source_strength_score",
        "market_reaction": "ranking_market_reaction_score",
        "sentiment_alignment": "ranking_sentiment_alignment_score",
    }

    total_weight = sum(WEIGHTS.values())

    raw_scores = []
    coverage_scores = []

    for _, row in df.iterrows():

        weighted_total = 0
        available_weight = 0

        for component, column in components.items():

            value = row[column]
            weight = WEIGHTS[component]

            if pd.isna(value):
                continue

            weighted_total += value * weight
            available_weight += weight

        if available_weight == 0:
            raw_scores.append(np.nan)
        else:
            raw_scores.append(
                weighted_total / available_weight
            )

        coverage_scores.append(
            available_weight / total_weight * 100
        )

    df["pre_guardrail_score"] = raw_scores
    df["score_coverage_pct"] = coverage_scores

    # --------------------------------------------------------
    # CREDIBILITY SAFEGUARD
    # --------------------------------------------------------

    # Events with weak validation cannot reach high tiers
    # solely because their assets experienced large movements.

    final_scores = []
    adjustments = []

    for _, row in df.iterrows():

        raw_score = row["pre_guardrail_score"]
        credibility = row["event_score"]

        if pd.isna(raw_score) or pd.isna(credibility):
            final_scores.append(np.nan)
            adjustments.append(np.nan)
            continue

        final_score = raw_score

        if credibility < 35:
            final_score = min(final_score, 44.9)

        elif credibility < 50:
            final_score = min(final_score, 54.9)

        adjustments.append(final_score - raw_score)
        final_scores.append(final_score)

    df["credibility_guardrail_adjustment"] = adjustments
    df["intelligence_score"] = final_scores

    # --------------------------------------------------------
    # INTELLIGENCE TIERS
    # --------------------------------------------------------

    df["intelligence_tier"] = np.select(
        [
            df["intelligence_score"] >= 80,
            df["intelligence_score"] >= 65,
            df["intelligence_score"] >= 50,
            df["intelligence_score"] >= 35,
            df["intelligence_score"] < 35,
        ],
        [
            "Tier 1 - Exceptional",
            "Tier 2 - High",
            "Tier 3 - Moderate",
            "Tier 4 - Low",
            "Tier 5 - Very Low",
        ],
        default="Unranked"
    )

    # --------------------------------------------------------
    # DATA COVERAGE
    # --------------------------------------------------------

    df["ranking_data_confidence"] = np.select(
        [
            df["score_coverage_pct"] >= 90,
            df["score_coverage_pct"] >= 70,
            df["score_coverage_pct"] >= 50,
        ],
        [
            "High data coverage",
            "Moderate data coverage",
            "Limited data coverage",
        ],
        default="Insufficient data coverage"
    )

    # --------------------------------------------------------
    # MARKET REACTION STATUS
    # --------------------------------------------------------

    df["ranking_market_status"] = np.select(
        [
            df["impact_status"].eq("Complete"),
            df["impact_status"].str.contains(
                "Partial",
                case=False,
                na=False
            ),
            df["impact_status"].str.contains(
                "Event observation only|No market observation",
                case=False,
                na=False
            ),
        ],
        [
            "Complete post-event observations",
            "Partial post-event observations",
            "Insufficient post-event observations",
        ],
        default="Check market observation status"
    )

    # --------------------------------------------------------
    # MARKET DIRECTION
    # --------------------------------------------------------

    df["market_reaction_direction"] = np.select(
        [
            df["ranking_market_return_pct"] > 0,
            df["ranking_market_return_pct"] < 0,
            df["ranking_market_return_pct"] == 0,
        ],
        [
            "Positive",
            "Negative",
            "Flat",
        ],
        default="Unavailable"
    )

    return df


# ============================================================
# EXPLANATIONS
# ============================================================

def build_explanations(df):

    explanations = []

    for _, row in df.iterrows():

        reasons = []

        credibility = row["event_score"]
        source = row["ranking_source_strength_score"]
        reaction = row["ranking_market_reaction_score"]
        alignment = row["ranking_sentiment_alignment_score"]

        if pd.notna(credibility):

            if credibility >= 80:
                reasons.append("Strong event validation")

            elif credibility >= 65:
                reasons.append("Promising event validation")

            elif credibility < 50:
                reasons.append("Weak event validation")

        if pd.notna(source):

            if source >= 70:
                reasons.append("Broad source coverage")

            elif source < 30:
                reasons.append("Limited source coverage")

        if pd.notna(reaction):

            if reaction >= 70:
                reasons.append("Strong measured market reaction")

            elif reaction >= 40:
                reasons.append("Moderate measured market reaction")

            else:
                reasons.append("Limited measured market reaction")

        if pd.isna(reaction):
            reasons.append("Insufficient post-event market data")

        if pd.notna(alignment):

            if alignment == 100:
                reasons.append("Sentiment aligned with price direction")

            elif alignment == 50:
                reasons.append("Neutral or flat sentiment")

            elif alignment == 0:
                reasons.append("Sentiment and price diverged")

        if pd.notna(row["credibility_guardrail_adjustment"]):

            if row["credibility_guardrail_adjustment"] < 0:
                reasons.append("Score capped by credibility safeguard")

        if row["score_coverage_pct"] < 70:
            reasons.append("Limited scoring data coverage")

        explanations.append(
            "; ".join(reasons)
            if reasons
            else "Insufficient evidence"
        )

    df["ranking_explanation"] = explanations

    return df


# ============================================================
# SAVE REPORT
# ============================================================

def save_report(df):

    print("\nSaving V2 intelligence ranking...")

    df = df.sort_values(
        ["intelligence_score", "event_score"],
        ascending=[False, False],
        na_position="last"
    ).reset_index(drop=True)

    df["intelligence_rank"] = np.arange(1, len(df) + 1)

    write_csv(df, OUTPUT_FILE)

    return df


# ============================================================
# SUMMARY
# ============================================================

def print_summary(df):

    print("\n" + "=" * 70)
    print("          EVENT INTELLIGENCE RANKING ENGINE V2")
    print("=" * 70)

    print(f"\nRecords ranked: {len(df)}")

    print("\nIntelligence tiers:")
    print(df["intelligence_tier"].value_counts().to_string())

    print("\nData coverage:")
    print(df["ranking_data_confidence"].value_counts().to_string())

    print("\nMarket observation status:")
    print(df["ranking_market_status"].value_counts().to_string())

    print("\nCredibility safeguard:")
    print(
        "Events below 35 validation points are capped at 44.9."
    )
    print(
        "Events below 50 validation points are capped at 54.9."
    )

    columns = [
        "intelligence_rank",
        "asset",
        "narrative",
        "event_score",
        "intelligence_score",
        "intelligence_tier",
        "ranking_market_reaction_score",
        "ranking_sentiment_alignment_score",
        "score_coverage_pct",
    ]

    print("\nTop 15 event-asset combinations:")

    print(
        df[columns]
        .head(15)
        .round(2)
        .to_string(index=False)
    )

    print("\nSaved to:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("          EVENT INTELLIGENCE RANKING ENGINE V2")
    print("=" * 70)

    df = load_data()

    df = calculate_credibility(df)

    df = calculate_source_strength(df)

    df = calculate_market_reaction(df)

    df = calculate_sentiment_alignment(df)

    df = calculate_intelligence_score(df)

    df = build_explanations(df)

    report = save_report(df)

    print_summary(report)


if __name__ == "__main__":
    main()

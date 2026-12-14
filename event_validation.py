
import hashlib
import warnings

import numpy as np
from config import DATA_DIR
from pipeline_io import write_csv
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = DATA_DIR / "narrative_articles.csv"
SOURCE_FILE = DATA_DIR / "source_intelligence.csv"

OUTPUT_NARRATIVES = DATA_DIR / "validated_narratives_v4.csv"
OUTPUT_ARTICLES = DATA_DIR / "validated_articles_v4.csv"

MIN_ARTICLES = 3

WEIGHTS = {
    "coverage": 25,
    "publisher_diversity": 20,
    "recency": 20,
    "sentiment_consistency": 10,
    "event_specificity": 15,
    "source_evidence": 10,
}

# Editorial publisher categories.
# These are not proof of independent ownership.

EDITORIAL_TYPES = {
    "wire_service",
    "independent_news_publisher",
    "financial_commentary",
    "crypto_publisher",
    "other_specialist_publisher",
}

CORPORATE_TYPES = {
    "corporate_primary_source",
}

PLATFORM_TYPES = {
    "platform_or_mixed",
}


# ============================================================
# COMMENTARY AND EVENT PATTERNS
# ============================================================

COMMENTARY_PATTERNS = [
    r"\bprice prediction\b",
    r"\bprice forecast\b",
    r"\bprice outlook\b",
    r"\bprice target\b",
    r"\bhow much .* worth\b",
    r"\bwhat could .* be worth\b",
    r"\bwhat will .* be worth\b",
    r"\bworth by 20\d{2}\b",
    r"\bwhere will .* be by 20\d{2}\b",
    r"\bis .* a buy\b",
    r"\bshould you buy\b",
    r"\bshould you invest\b",
    r"\bstocks to buy\b",
    r"\btop stocks\b",
    r"\bshares to buy\b",
    r"\bbuy or sell\b",
    r"\bhold or sell\b",
    r"\banalysts? (?:say|predict|expect|forecast)\b",
    r"\bprice prediction for\b",
    r"\bforecast for 20\d{2}\b",
    r"\bcurrent price of .* for\b",
    r"\bhow low can .* price go\b",
    r"\bhow high can .* price go\b",
    r"\bmarket outlook\b",
    r"\btechnical analysis\b",
]

EVENT_PATTERNS = [
    r"\bannounces?\b",
    r"\blaunch(?:es|ed)?\b",
    r"\bacquires?\b",
    r"\bbought\b",
    r"\bbuyout\b",
    r"\bdeal\b",
    r"\bagreement\b",
    r"\bpartners?\b",
    r"\bpartnership\b",
    r"\bsues?\b",
    r"\blawsuit\b",
    r"\bprotest(?:s|ers)?\b",
    r"\binvestigation\b",
    r"\bregulator\b",
    r"\bapproved\b",
    r"\bapproval\b",
    r"\bban(?:ned)?\b",
    r"\bfined\b",
    r"\brecall(?:s|ed)?\b",
    r"\bproduction\b",
    r"\bshuts? down\b",
    r"\bwind(?:s|ing)? down\b",
    r"\bearnings\b",
    r"\bquarterly results\b",
    r"\brevenue\b",
    r"\bprofit\b",
    r"\bCEO\b",
    r"\bresigns?\b",
    r"\bappoints?\b",
    r"\bsteps down\b",
    r"\bdata breach\b",
    r"\boutage\b",
    r"\bexploit\b",
    r"\bhack(?:ed)?\b",
    r"\bsec\b",
    r"\bETF\b",
    r"\bfiles? for\b",
    r"\bsecures?\b",
    r"\bexpands?\b",
    r"\bopens?\b",
    r"\bcloses?\b",
    r"\bdelays?\b",
    r"\bcuts?\b",
    r"\bslashing\b",
    r"\brecovers?\b",
    r"\bcrashes?\b",
    r"\bsurges?\b",
    r"\bplunges?\b",
    r"\bdrops?\b",
    r"\brises?\b",
]

COMMENTARY_RE = pd.Series(COMMENTARY_PATTERNS).str.cat(sep="|")

EVENT_RE = pd.Series(EVENT_PATTERNS).str.cat(sep="|")


# ============================================================
# HELPERS
# ============================================================

def safe_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def parse_dates(series):

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        return pd.to_datetime(
            series,
            errors="coerce",
            utc=True,
        )


def make_event_key(narrative, assets):

    text = (
        f"{safe_text(narrative).lower()}|"
        f"{safe_text(assets).lower()}"
    )

    return hashlib.sha1(
        text.encode("utf-8")
    ).hexdigest()[:12]


def score_coverage(article_count):

    return min(
        25,
        round((article_count / 15) * 25, 2),
    )


def score_publisher_diversity(publisher_count):

    return min(
        20,
        round((publisher_count / 8) * 20, 2),
    )


def score_recency(latest_date, reference_date):

    if pd.isna(latest_date):
        return 0

    age_days = max(
        0,
        (reference_date - latest_date).total_seconds() / 86400,
    )

    if age_days <= 1:
        return 20

    if age_days <= 3:
        return 17

    if age_days <= 7:
        return 14

    if age_days <= 14:
        return 10

    if age_days <= 30:
        return 6

    if age_days <= 60:
        return 3

    return 0


def score_sentiment_consistency(scores):

    values = pd.to_numeric(
        scores,
        errors="coerce",
    ).dropna()

    if len(values) < 2:
        return 3

    mean = values.mean()
    std = values.std()

    if pd.isna(std):
        std = 0

    if abs(mean) < 0.05:
        return 5

    consistency = max(
        0,
        1 - min(std, 1),
    )

    return round(
        10 * consistency,
        2,
    )


def is_commentary(title):

    import re

    return bool(
        re.search(
            COMMENTARY_RE,
            safe_text(title),
            flags=re.IGNORECASE,
        )
    )


def is_specific_event(title):

    import re

    return bool(
        re.search(
            EVENT_RE,
            safe_text(title),
            flags=re.IGNORECASE,
        )
    )


def unique_publishers(df, allowed_types=None):

    selected = df.copy()

    if allowed_types is not None:

        selected = selected[
            selected["publisher_type"].isin(allowed_types)
        ]

    publishers = (
        selected["normalised_publisher"]
        .replace("", np.nan)
        .dropna()
        .nunique()
    )

    return int(publishers)


# ============================================================
# SOURCE INTELLIGENCE METRICS
# ============================================================

def get_source_metrics(df):

    editorial = unique_publishers(
        df,
        EDITORIAL_TYPES,
    )

    wire = unique_publishers(
        df,
        {"wire_service"},
    )

    corporate = unique_publishers(
        df,
        CORPORATE_TYPES,
    )

    platforms = unique_publishers(
        df,
        PLATFORM_TYPES,
    )

    unknown = unique_publishers(
        df,
        {"publisher_origin_unknown"},
    )

    attributed = (
        df["attributed_origin"]
        .replace("", np.nan)
        .dropna()
        .nunique()
    )

    return {
        "editorial_publisher_count": editorial,
        "wire_service_count": wire,
        "corporate_source_count": corporate,
        "platform_publisher_count": platforms,
        "unclassified_publisher_count": unknown,
        "attributed_origin_count": int(attributed),
    }


def get_source_evidence_score(metrics):

    score = 0

    # Wire services are identifiable reporting organisations.
    if metrics["wire_service_count"] > 0:
        score += 4

    # Explicit attribution provides additional traceability.
    if metrics["attributed_origin_count"] > 0:
        score += 6

    return min(10, score)


# ============================================================
# CLASSIFICATION
# ============================================================

def classify_event(
    total_score,
    commentary_ratio,
    editorial_publishers,
    article_count,
):

    reasons = []

    if commentary_ratio >= 0.60:

        classification = "Commentary / Market Analysis"

        reasons.append(
            "High proportion of commentary or predictions"
        )

    elif editorial_publishers <= 1:

        classification = "Low Editorial Publisher Diversity"

        reasons.append(
            "Limited recognised editorial publisher diversity"
        )

    elif article_count < 4:

        classification = "Limited Coverage"

        reasons.append(
            "Small number of distinct articles"
        )

    elif total_score >= 80:

        classification = "Strong Event Candidate"

    elif total_score >= 65:

        classification = "Promising Event Candidate"

    elif total_score >= 50:

        classification = "Needs Review"

    else:

        classification = "Low Confidence"

    return classification, reasons


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("          FINANCIAL EVENT VALIDATION ENGINE V4")
print("=" * 65)

print("\n[1/7] Loading narrative and source intelligence data...")

articles = pd.read_csv(INPUT_FILE)
source = pd.read_csv(SOURCE_FILE)

print("Narrative articles loaded:", len(articles))
print("Source intelligence rows:", len(source))


required_columns = [
    "article_key",
    "title",
    "url",
    "source_name",
    "published_at",
    "sentiment_score",
    "assets",
    "narrative_id",
    "narrative",
]

missing = [
    col
    for col in required_columns
    if col not in articles.columns
]

if missing:

    raise ValueError(
        f"Missing columns in narrative file: {missing}"
    )


source_columns = [
    "article_key",
    "publisher_type",
    "normalised_publisher",
    "attributed_origin",
    "source_origin",
    "duplicate_group",
    "duplicate_type",
    "duplicate_confidence",
    "similarity_score",
    "duplicate_count",
]

missing_source = [
    col
    for col in source_columns
    if col not in source.columns
]

if missing_source:

    raise ValueError(
        f"Missing columns in source intelligence file: {missing_source}"
    )


# ============================================================
# MERGE SOURCE INTELLIGENCE
# ============================================================

print("\n[2/7] Merging source intelligence...")

source_info = source[
    source_columns
].drop_duplicates(
    subset="article_key",
    keep="first",
)

articles = articles.merge(
    source_info,
    on="article_key",
    how="left",
    validate="many_to_one",
)

articles["publisher_type"] = (
    articles["publisher_type"]
    .fillna("publisher_origin_unknown")
)

articles["normalised_publisher"] = (
    articles["normalised_publisher"]
    .fillna("")
)

articles["source_origin"] = (
    articles["source_origin"]
    .fillna("unknown")
)

articles["duplicate_type"] = (
    articles["duplicate_type"]
    .fillna("unique")
)

articles["duplicate_confidence"] = (
    articles["duplicate_confidence"]
    .fillna("high")
)

articles["attributed_origin"] = (
    articles["attributed_origin"]
    .fillna("")
)

articles["duplicate_group"] = (
    articles["duplicate_group"]
    .fillna("")
)

articles["published_at"] = parse_dates(
    articles["published_at"]
)

articles["sentiment_score"] = pd.to_numeric(
    articles["sentiment_score"],
    errors="coerce",
)

# If an article has no source normalisation, use its source name.
missing_normalised = articles["normalised_publisher"].eq("")

articles.loc[
    missing_normalised,
    "normalised_publisher",
] = (
    articles.loc[
        missing_normalised,
        "source_name",
    ]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)

unknown_count = articles[
    "publisher_type"
].eq("publisher_origin_unknown").sum()

print("Articles after merge:", len(articles))

print(
    "Articles with unclassified publisher origin:",
    unknown_count,
)


# ============================================================
# DUPLICATE-AWARE COVERAGE
# ============================================================

print("\n[3/7] Calculating duplicate-aware coverage...")

articles["coverage_status"] = "counted"

# Exact duplicate groups: retain one record per group.
exact_mask = articles["duplicate_type"].eq(
    "exact_duplicate"
)

exact_rows = articles[
    exact_mask
].sort_values(
    "published_at",
    na_position="last",
)

exact_drop = exact_rows.duplicated(
    subset="duplicate_group",
    keep="first",
)

articles.loc[
    exact_rows.index[exact_drop],
    "coverage_status",
] = "exact_duplicate_not_counted"


# Syndicated copies: retain one record per group.
syndicated_mask = articles["duplicate_type"].eq(
    "possible_syndicated_copy"
)

syndicated_rows = articles[
    syndicated_mask
].sort_values(
    "published_at",
    na_position="last",
)

syndicated_drop = syndicated_rows.duplicated(
    subset="duplicate_group",
    keep="first",
)

articles.loc[
    syndicated_rows.index[syndicated_drop],
    "coverage_status",
] = "likely_syndicated_not_counted"


# Similar headlines remain included.
articles.loc[
    articles["duplicate_type"].eq("similar_headline"),
    "coverage_status",
] = "similar_headline_retained"


articles["article_counted"] = articles[
    "coverage_status"
].isin([
    "counted",
    "similar_headline_retained",
])

articles["is_commentary"] = articles[
    "title"
].apply(is_commentary)

articles["is_specific_event"] = articles[
    "title"
].apply(is_specific_event)

print(
    "Exact duplicate entries not counted:",
    int(exact_drop.sum()),
)

print(
    "Likely syndicated entries not counted:",
    int(syndicated_drop.sum()),
)

print(
    "Similar headline entries retained:",
    articles["coverage_status"].eq(
        "similar_headline_retained"
    ).sum(),
)


# ============================================================
# EVENT VALIDATION
# ============================================================

print("\n[4/7] Validating discovered narratives...")

clustered = articles[
    articles["narrative_id"].notna()
    & (articles["narrative_id"] != -1)
].copy()

reference_date = articles[
    "published_at"
].max()

if pd.isna(reference_date):

    reference_date = pd.Timestamp.now(
        tz="UTC"
    )

results = []

for narrative_id, group in clustered.groupby(
    "narrative_id"
):

    counted = group[
        group["article_counted"]
    ].copy()

    if len(counted) < MIN_ARTICLES:
        continue

    narrative = safe_text(
        group["narrative"].iloc[0]
    )

    assets = ", ".join(
        sorted({
            asset.strip()
            for value in group["assets"].dropna()
            for asset in str(value).split(",")
            if asset.strip()
        })
    )

    article_count = len(counted)

    raw_article_count = len(group)

    publisher_count = unique_publishers(
        counted
    )

    source_metrics = get_source_metrics(
        counted
    )

    editorial_publishers = source_metrics[
        "editorial_publisher_count"
    ]

    commentary_ratio = counted[
        "is_commentary"
    ].mean()

    event_ratio = counted[
        "is_specific_event"
    ].mean()

    latest_date = counted[
        "published_at"
    ].max()

    average_sentiment = counted[
        "sentiment_score"
    ].mean()

    sentiment_std = counted[
        "sentiment_score"
    ].std()

    if pd.isna(sentiment_std):
        sentiment_std = 0

    # --------------------------------------------------------
    # SCORING
    # --------------------------------------------------------

    coverage_score = score_coverage(
        article_count
    )

    diversity_score = score_publisher_diversity(
        editorial_publishers
    )

    recency_score = score_recency(
        latest_date,
        reference_date,
    )

    sentiment_consistency_score = (
        score_sentiment_consistency(
            counted["sentiment_score"]
        )
    )

    specificity_score = round(
        event_ratio * 15,
        2,
    )

    source_score = get_source_evidence_score(
        source_metrics
    )

    total_score = round(
        coverage_score
        + diversity_score
        + recency_score
        + sentiment_consistency_score
        + specificity_score
        + source_score,
        2,
    )

    # --------------------------------------------------------
    # CLASSIFICATION
    # --------------------------------------------------------

    classification, reasons = classify_event(
        total_score,
        commentary_ratio,
        editorial_publishers,
        article_count,
    )

    if 0.30 <= commentary_ratio < 0.60:

        reasons.append(
            "Contains a notable amount of commentary"
        )

    if source_metrics["unclassified_publisher_count"] > 0:

        reasons.append(
            "Some publisher origins remain unclassified"
        )

    if source_metrics["corporate_source_count"] > 0:

        reasons.append(
            "Includes corporate primary-source coverage"
        )

    if source_metrics["platform_publisher_count"] > 0:

        reasons.append(
            "Includes distribution-platform coverage"
        )

    if editorial_publishers == 0:

        reasons.append(
            "No recognised editorial publisher types identified"
        )

    if pd.notna(latest_date):

        if latest_date < reference_date - pd.Timedelta(days=30):

            reasons.append(
                "Older coverage"
            )

    if event_ratio < 0.30:

        reasons.append(
            "Few headlines describe a specific development"
        )

    if not reasons:

        reasons.append(
            "No major validation warnings detected"
        )

    event_key = make_event_key(
        narrative,
        assets,
    )

    results.append({

        "event_key": event_key,
        "narrative_id": narrative_id,
        "narrative": narrative,
        "assets": assets,

        "total_score": total_score,
        "classification": classification,
        "validation_reasons": "; ".join(reasons),

        # Coverage
        "article_count": article_count,
        "raw_article_count": raw_article_count,

        # Publisher metrics
        "publisher_count": publisher_count,
        "editorial_publisher_count": editorial_publishers,
        "wire_service_count": source_metrics[
            "wire_service_count"
        ],
        "corporate_source_count": source_metrics[
            "corporate_source_count"
        ],
        "platform_publisher_count": source_metrics[
            "platform_publisher_count"
        ],
        "unclassified_publisher_count": source_metrics[
            "unclassified_publisher_count"
        ],
        "attributed_origin_count": source_metrics[
            "attributed_origin_count"
        ],

        # Content metrics
        "commentary_ratio": round(
            commentary_ratio,
            3,
        ),
        "specific_event_ratio": round(
            event_ratio,
            3,
        ),

        # Sentiment
        "average_sentiment": round(
            average_sentiment,
            4,
        ) if pd.notna(average_sentiment) else np.nan,

        "sentiment_std": round(
            sentiment_std,
            4,
        ),

        # Dates and examples
        "latest_article": latest_date,
        "example_headline": counted.iloc[0]["title"],
        "example_url": counted.iloc[0]["url"],

        # Score components
        "coverage_score": coverage_score,
        "publisher_diversity_score": diversity_score,
        "recency_score": recency_score,
        "sentiment_consistency_score": sentiment_consistency_score,
        "event_specificity_score": specificity_score,
        "source_evidence_score": source_score,
    })


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n[5/7] Ranking validated events...")

validated = pd.DataFrame(results)

if not validated.empty:

    validated = validated.sort_values(
        ["total_score", "article_count"],
        ascending=[False, False],
    ).reset_index(drop=True)

    validated.insert(
        0,
        "rank",
        range(1, len(validated) + 1),
    )

write_csv(validated, OUTPUT_NARRATIVES)

write_csv(articles, OUTPUT_ARTICLES)


# ============================================================
# REPORT
# ============================================================

print("\n[6/7] Generating validation report...")

print("\n" + "=" * 65)
print("          EVENT VALIDATION ENGINE V4 COMPLETED")
print("=" * 65)

print("\nNarratives evaluated:", len(validated))

if not validated.empty:

    print("\nClassification distribution:")

    print(
        validated["classification"]
        .value_counts()
        .to_string()
    )

    print("\nTop event candidates:")

    display_columns = [
        "rank",
        "narrative",
        "total_score",
        "classification",
        "article_count",
        "editorial_publisher_count",
        "corporate_source_count",
        "platform_publisher_count",
        "unclassified_publisher_count",
        "average_sentiment",
    ]

    print(
        validated[display_columns]
        .head(15)
        .to_string(index=False)
    )

    print("\nScore component verification:")

    print(
        "Maximum possible score:",
        sum(WEIGHTS.values()),
    )

    first = validated.iloc[0]

    breakdown = {
        "Coverage": first["coverage_score"],
        "Publisher diversity": first["publisher_diversity_score"],
        "Recency": first["recency_score"],
        "Sentiment consistency": first["sentiment_consistency_score"],
        "Event specificity": first["event_specificity_score"],
        "Source evidence": first["source_evidence_score"],
    }

    for name, value in breakdown.items():

        print(
            f"{name:<27} {value:>6.2f}"
        )

    print(
        f"{'TOTAL':<27} {first['total_score']:>6.2f}"
    )

else:

    print(
        "No narratives met the minimum article threshold."
    )


print("\n[7/7] Output files saved:")

print(" -", OUTPUT_NARRATIVES)
print(" -", OUTPUT_ARTICLES)

print("\nIMPORTANT:")
print(
    "Publisher diversity is not proof of independent ownership."
)
print(
    "Event scores are heuristic candidates, not verified facts."
)
print(
    "These results are not investment recommendations."
)

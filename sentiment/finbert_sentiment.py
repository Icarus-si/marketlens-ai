"""Score new financial news headlines with FinBERT and preserve old scores."""
import sys

# Fix Windows console encoding for international headlines.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace"
    )

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(
        encoding="utf-8",
        errors="replace"
    )
import pandas as pd

from config import DATA_DIR
from pipeline_io import previous, write_csv

MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 16

SENTIMENT_COLUMNS = [
    "sentiment_label",
    "sentiment_confidence",
    "sentiment_score",
]

KEY_COLUMNS = ["asset", "url"]


def load_csv(path):
    """Read a CSV safely, returning an empty frame if it does not exist."""
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Could not read {path}: {exc}") from exc


def score_headlines(texts):
    """Run FinBERT on a list of headline strings."""
    print(f"Loading FinBERT model: {MODEL_NAME}")
    print("The first run may take a few minutes to download the model.")

    from transformers import pipeline
    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=-1,
    )

    predictions = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        results = classifier(
            batch,
            truncation=True,
            max_length=256,
        )
        predictions.extend(results)

        completed = min(start + len(batch), len(texts))
        print(f"Scored {completed}/{len(texts)} new headlines")

    labels = []
    confidence_scores = []
    sentiment_scores = []

    for prediction in predictions:
        label = str(prediction["label"]).lower()
        confidence = float(prediction["score"])

        labels.append(label)
        confidence_scores.append(confidence)

        if label == "positive":
            sentiment_scores.append(confidence)
        elif label == "negative":
            sentiment_scores.append(-confidence)
        else:
            sentiment_scores.append(0.0)

    return pd.DataFrame(
        {
            "sentiment_label": labels,
            "sentiment_confidence": confidence_scores,
            "sentiment_score": sentiment_scores,
        }
    )


def main():
    input_path = DATA_DIR / "news_raw.csv"
    output_path = DATA_DIR / "news_scored.csv"

    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        return

    raw_df = load_csv(input_path)

    if raw_df.empty:
        print("The news archive is empty. Collect news before scoring.")
        return

    required_columns = {"asset", "title", "url"}
    missing_columns = required_columns - set(raw_df.columns)

    if missing_columns:
        print(
            "The news archive is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
        return

    raw_df["asset"] = raw_df["asset"].fillna("").astype(str).str.upper().str.strip()
    raw_df["url"] = raw_df["url"].fillna("").astype(str).str.strip()
    raw_df["title"] = raw_df["title"].fillna("").astype(str).str.strip()

    raw_df = raw_df[
        (raw_df["asset"] != "")
        & (raw_df["url"] != "")
        & (raw_df["title"] != "")
    ].copy()

    # One row per asset/article URL.
    raw_df = raw_df.drop_duplicates(
        subset=KEY_COLUMNS,
        keep="first",
    ).reset_index(drop=True)

    if raw_df.empty:
        print("No valid headlines were found in the news archive.")
        return

    cache_keys = KEY_COLUMNS + ["title"]
    old_scored = load_csv(previous(output_path))

    if not old_scored.empty and all(
        column in old_scored.columns
        for column in cache_keys + SENTIMENT_COLUMNS
    ):
        old_scored["asset"] = (
            old_scored["asset"].fillna("").astype(str).str.upper().str.strip()
        )
        old_scored["url"] = old_scored["url"].fillna("").astype(str).str.strip()

        old_scores = old_scored[
            cache_keys + SENTIMENT_COLUMNS
        ].drop_duplicates(
            subset=KEY_COLUMNS,
            keep="first",
        )
    else:
        old_scores = pd.DataFrame(
            columns=cache_keys + SENTIMENT_COLUMNS
        )

    # Start with the current archive's metadata and attach any existing scores.
    df = raw_df.merge(
        old_scores,
        on=cache_keys,
        how="left",
    )

    for column in SENTIMENT_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA

    missing_scores = (
        df["sentiment_label"].isna()
        | df["sentiment_confidence"].isna()
        | df["sentiment_score"].isna()
    )

    new_count = int(missing_scores.sum())
    retained_count = len(df) - new_count

    print(f"Articles in news archive: {len(df)}")
    print(f"Previously scored articles retained: {retained_count}")
    print(f"New articles to score: {new_count}")

    if new_count:
        new_texts = df.loc[missing_scores, "title"].tolist()
        new_predictions = score_headlines(new_texts)

        # Assign by row position to avoid index alignment surprises.
        for column in SENTIMENT_COLUMNS:
            df.loc[missing_scores, column] = new_predictions[column].to_numpy()
    else:
        print("No new headlines need scoring. Existing scores are up to date.")

    df["sentiment_confidence"] = pd.to_numeric(
        df["sentiment_confidence"],
        errors="coerce",
    )
    df["sentiment_score"] = pd.to_numeric(
        df["sentiment_score"],
        errors="coerce",
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(df, output_path)

    print(f"\nSaved scored archive to: {output_path}")
    print(f"Total scored articles: {len(df)}")
    print("\nSentiment distribution:")
    print(df["sentiment_label"].value_counts(dropna=False).to_string())

    print("\nSample results:")
    print(
        df[
            ["asset", "title", "sentiment_label", "sentiment_score"]
        ].head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()

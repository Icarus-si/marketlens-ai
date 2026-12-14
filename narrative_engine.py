
import re
from config import DATA_DIR
from pipeline_io import write_csv
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = DATA_DIR / "news_quality_report.csv"
SUMMARY_FILE = DATA_DIR / "narratives.csv"
ARTICLES_FILE = DATA_DIR / "narrative_articles.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Clustering settings
EPS = 0.20
MIN_SAMPLES = 3


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def clean_text(text):
    """Basic headline cleaning."""

    text = str(text).lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def make_unique_articles(df):
    """
    Merge repeated URLs so the same article is not
    counted multiple times for different assets.
    """

    df = df.copy()

    df["url"] = df["url"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").astype(str)

    df["article_key"] = df["url"].str.strip()

    missing_url = df["article_key"].eq("")

    df.loc[missing_url, "article_key"] = (
        df.loc[missing_url, "title"].apply(clean_text)
    )

    def join_assets(values):

        assets = sorted(set(
            str(value).strip()
            for value in values
            if pd.notna(value) and str(value).strip()
        ))

        return ", ".join(assets)

    articles = (
        df.groupby("article_key", as_index=False)
        .agg(
            title=("title", "first"),
            url=("url", "first"),
            source_name=("source_name", "first"),
            published_at=("published_at", "max"),
            sentiment_score=("sentiment_score", "mean"),
            assets=("asset", join_assets)
        )
    )

    return articles


def generate_narrative_labels(texts, cluster_ids):
    """Extract useful keywords for each discovered cluster."""

    stop_words = set(ENGLISH_STOP_WORDS)

    stop_words.update({
        "stock", "stocks", "share", "shares",
        "market", "markets", "price", "prices",
        "trading", "trades", "today", "latest",
        "update", "news", "finance", "financial",
        "company", "companies", "investor", "investors",
        "year", "years", "week", "month"
    })

    vectorizer = TfidfVectorizer(
        stop_words=list(stop_words),
        ngram_range=(1, 2),
        min_df=1,
        max_features=5000,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b"
    )

    matrix = vectorizer.fit_transform(texts)

    terms = np.array(
        vectorizer.get_feature_names_out()
    )

    labels = {}

    for cluster_id in sorted(set(cluster_ids)):

        if cluster_id == -1:
            continue

        indices = np.where(cluster_ids == cluster_id)[0]

        cluster_matrix = matrix[indices]

        average_scores = np.asarray(
            cluster_matrix.mean(axis=0)
        ).flatten()

        top_indices = average_scores.argsort()[::-1][:4]

        top_terms = terms[top_indices]

        useful_terms = [
            term for term in top_terms
            if term.strip()
        ]

        labels[cluster_id] = (
            " / ".join(useful_terms[:3])
            if useful_terms
            else f"Market narrative {cluster_id}"
        )

    return labels


# --------------------------------------------------
# MAIN ENGINE
# --------------------------------------------------

def main():

    print("\n" + "=" * 55)
    print("       SEMANTIC FINANCIAL NARRATIVE ENGINE")
    print("=" * 55)

    # --------------------------------------------------
    # 1. LOAD AND FILTER NEWS
    # --------------------------------------------------

    print("\n[1/6] Loading quality-filtered news dataset...")

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "asset",
        "title",
        "sentiment_score",
        "published_at",
        "url",
        "source_name",
        "quality_status"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    original_count = len(df)

    excluded_count = (
        df["quality_status"] == "Exclude"
    ).sum()

    review_count = (
        df["quality_status"] == "Review"
    ).sum()

    # Only Keep articles enter narrative discovery
    df = df[
        df["quality_status"] == "Keep"
    ].copy()

    print(f"Original news rows:       {original_count:,}")
    print(f"Excluded non-news pages:  {excluded_count:,}")
    print(f"Articles marked Review:   {review_count:,}")
    print(f"Articles retained:        {len(df):,}")

    df = df.dropna(subset=["title"]).copy()

    df["title"] = df["title"].astype(str)

    # --------------------------------------------------
    # 2. REMOVE DUPLICATE ARTICLES
    # --------------------------------------------------

    print("\n[2/6] Removing duplicate article entries...")

    articles = make_unique_articles(df)

    articles["clean_title"] = (
        articles["title"].apply(clean_text)
    )

    articles = articles[
        articles["clean_title"].str.len() > 10
    ].reset_index(drop=True)

    print(f"Unique articles: {len(articles):,}")

    if len(articles) < MIN_SAMPLES:
        raise ValueError(
            "Not enough unique articles to cluster."
        )

    # --------------------------------------------------
    # 3. LOAD SEMANTIC MODEL
    # --------------------------------------------------

    print("\n[3/6] Loading Sentence Transformer model...")

    print(
        "The first run downloads the model. "
        "Later runs use the cache."
    )

    model = SentenceTransformer(MODEL_NAME)

    # --------------------------------------------------
    # 4. GENERATE SEMANTIC EMBEDDINGS
    # --------------------------------------------------

    print("\n[4/6] Converting headlines into semantic embeddings...")

    embeddings = model.encode(
        articles["clean_title"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    print(f"Embedding shape: {embeddings.shape}")

    # --------------------------------------------------
    # 5. DISCOVER FINANCIAL NARRATIVES
    # --------------------------------------------------

    print("\n[5/6] Discovering financial narratives...")

    clusterer = DBSCAN(
        eps=EPS,
        min_samples=MIN_SAMPLES,
        metric="cosine",
        n_jobs=-1
    )

    cluster_ids = clusterer.fit_predict(embeddings)

    articles["narrative_id"] = cluster_ids

    labels = generate_narrative_labels(
        articles["clean_title"].tolist(),
        cluster_ids
    )

    articles["narrative"] = (
        articles["narrative_id"].map(labels)
    )

    articles.loc[
        articles["narrative_id"] == -1,
        "narrative"
    ] = "Unclustered / unrelated"

    # --------------------------------------------------
    # BUILD NARRATIVE SUMMARY
    # --------------------------------------------------

    summary_rows = []

    for cluster_id, group in articles[
        articles["narrative_id"] != -1
    ].groupby("narrative_id"):

        summary_rows.append({

            "narrative_id": cluster_id,

            "narrative": labels[cluster_id],

            "article_count": len(group),

            "average_sentiment": (
                group["sentiment_score"].mean()
            ),

            "assets": ", ".join(sorted(set(
                asset.strip()
                for values in group["assets"].dropna()
                for asset in str(values).split(",")
                if asset.strip()
            ))),

            "example_headline": group.iloc[0]["title"],

            "latest_article": group["published_at"].max(),

            "example_url": group.iloc[0]["url"]
        })

    summary = pd.DataFrame(summary_rows)

    if not summary.empty:

        summary = summary.sort_values(
            "article_count",
            ascending=False
        )

    # --------------------------------------------------
    # 6. SAVE RESULTS
    # --------------------------------------------------

    print("\n[6/6] Saving narrative results...")

    write_csv(articles, ARTICLES_FILE)

    write_csv(summary, SUMMARY_FILE)

    # --------------------------------------------------
    # QUALITY METRICS
    # --------------------------------------------------

    total_clusters = len(
        set(cluster_ids) - {-1}
    )

    noise_count = int(
        np.sum(cluster_ids == -1)
    )

    noise_percentage = (
        noise_count / len(cluster_ids) * 100
    )

    print("\n" + "=" * 55)
    print("       NARRATIVE DISCOVERY COMPLETED")
    print("=" * 55)

    print(f"Original news rows:       {original_count:,}")
    print(f"Excluded non-news pages:  {excluded_count:,}")
    print(f"Articles marked Review:   {review_count:,}")
    print(f"Articles retained:        {len(df):,}")
    print(f"Unique articles:          {len(articles):,}")
    print(f"Narratives discovered:    {total_clusters}")
    print(f"Unclustered articles:     {noise_count:,}")
    print(f"Unclustered percentage:   {noise_percentage:.1f}%")

    # --------------------------------------------------
    # SILHOUETTE SCORE
    # --------------------------------------------------

    valid_mask = cluster_ids != -1

    valid_labels = cluster_ids[valid_mask]

    valid_embeddings = embeddings[valid_mask]

    if (
        len(set(valid_labels)) >= 2
        and len(valid_labels) > len(set(valid_labels))
    ):

        try:

            score = silhouette_score(
                valid_embeddings,
                valid_labels,
                metric="cosine",
                sample_size=min(1000, len(valid_labels)),
                random_state=42
            )

            print(f"Silhouette score:         {score:.3f}")

        except Exception:

            print(
                "Silhouette score:         Could not calculate"
            )

    else:

        print(
            "Silhouette score:         Not enough clusters"
        )

    # --------------------------------------------------
    # TOP DISCOVERED NARRATIVES
    # --------------------------------------------------

    print("\nTOP DISCOVERED NARRATIVES")

    print("-" * 55)

    if summary.empty:

        print("No meaningful clusters found.")

        print("Try adjusting EPS in the configuration.")

    else:

        for _, row in summary.head(15).iterrows():

            print(f"\n{row['narrative']}")

            print(f"Articles: {row['article_count']}")

            print(
                f"Sentiment: {row['average_sentiment']:.3f}"
            )

            print(f"Assets: {row['assets']}")

            print(f"Example: {row['example_headline']}")

    print("\nSaved files:")

    print(f"  {SUMMARY_FILE}")

    print(f"  {ARTICLES_FILE}")


if __name__ == "__main__":
    main()

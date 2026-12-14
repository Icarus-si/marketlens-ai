
"""Collect financial news from Google News RSS and maintain a persistent archive."""

import sys
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

# Ensure Windows PowerShell can display international characters.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# FIXED: Correct import name is TICKER_ALIASES.
from config import DATA_DIR, TICKER_ALIASES


NEWS_RSS_URL = "https://news.google.com/rss/search"

COLUMNS = [
    "asset",
    "source_name",
    "title",
    "published_at",
    "url",
]


def _prepare_news_frame(frame):
    """Keep expected columns and normalise text fields."""

    if frame is None or frame.empty:
        return pd.DataFrame(columns=COLUMNS)

    frame = frame.copy()

    for column in COLUMNS:
        if column not in frame.columns:
            frame[column] = ""

    frame = frame[COLUMNS]

    for column in COLUMNS:
        frame[column] = (
            frame[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    frame["asset"] = frame["asset"].str.upper()

    frame = frame[
        (frame["asset"] != "")
        & (frame["url"] != "")
        & (frame["title"] != "")
    ].copy()

    return frame


def scrape_news(tickers=None, hours=168):
    """Fetch recent articles and maintain the persistent news archive."""

    tickers = tickers or list(TICKER_ALIASES.keys())

    hours = max(1, min(int(hours), 168))
    days = max(1, (hours + 23) // 24)

    new_rows = []

    session = requests.Session()

    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 sentiment-dashboard/0.2"
        }
    )

    for ticker in tickers:

        ticker = ticker.upper()

        aliases = TICKER_ALIASES.get(ticker, [ticker])

        query = " OR ".join(
            f'"{alias}"' for alias in aliases
        )

        params = {
            "q": f"({query}) when:{days}d",
            "hl": "en-AU",
            "gl": "AU",
            "ceid": "AU:en",
        }

        try:

            response = session.get(
                NEWS_RSS_URL,
                params=params,
                timeout=30,
            )

            response.raise_for_status()

            root = ET.fromstring(response.content)

            for article in root.findall("./channel/item"):

                title = article.findtext(
                    "title", ""
                ).strip()

                url = article.findtext(
                    "link", ""
                ).strip()

                published_at = article.findtext(
                    "pubDate", ""
                ).strip()

                source_element = article.find("source")

                source_name = (
                    source_element.text.strip()
                    if source_element is not None
                    and source_element.text
                    else ""
                )

                if not title or not url:
                    continue

                new_rows.append(
                    {
                        "asset": ticker,
                        "source_name": source_name,
                        "title": title,
                        "published_at": published_at,
                        "url": url,
                    }
                )

            print(
                f"{ticker}: fetched news feed successfully."
            )

        except (
            requests.RequestException,
            ET.ParseError,
        ) as exc:

            print(
                f"Could not fetch news for {ticker}: {exc}"
            )

        time.sleep(1)

    new_df = _prepare_news_frame(
        pd.DataFrame(new_rows, columns=COLUMNS)
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = DATA_DIR / "news_raw.csv"

    # Load the existing archive.
    if output_path.exists():

        try:

            old_df = pd.read_csv(
                output_path,
                encoding="utf-8",
            )

            old_df = _prepare_news_frame(old_df)

            print(
                f"\nExisting archive: {len(old_df)} article rows."
            )

        except (
            OSError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ) as exc:

            print(
                f"\nWarning: could not read existing archive: {exc}"
            )

            old_df = pd.DataFrame(columns=COLUMNS)

    else:

        old_df = pd.DataFrame(columns=COLUMNS)

    # New articles take priority when a URL already exists.
    combined_df = pd.concat(
        [new_df, old_df],
        ignore_index=True,
    )

    before_deduplication = len(combined_df)

    combined_df = combined_df.drop_duplicates(
        subset=["asset", "url"],
        keep="first",
    )

    duplicates_removed = (
        before_deduplication - len(combined_df)
    )

    # Sort newest articles first.
    combined_df["_sort_date"] = pd.to_datetime(
        combined_df["published_at"],
        errors="coerce",
        utc=True,
    )

    combined_df = combined_df.sort_values(
        "_sort_date",
        ascending=False,
        na_position="last",
    )

    combined_df = combined_df.drop(
        columns=["_sort_date"]
    )

    combined_df = combined_df[COLUMNS]

    # Save using UTF-8.
    combined_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    print("\nNews archive updated successfully!")

    print(
        f"New feed rows collected: {len(new_df)}"
    )

    print(
        f"Duplicate rows removed: {duplicates_removed}"
    )

    print(
        f"Total articles in archive: {len(combined_df)}"
    )

    print(
        f"Saved to: {output_path}"
    )

    if not combined_df.empty:

        print("\nLatest archived articles:")

        print(
            combined_df.head(10).to_string(index=False)
        )

    else:

        print(
            "\nNo articles were available in this run "
            "or in the existing archive."
        )

    return combined_df


def main():

    # Collect the most recent seven days.
    scrape_news(hours=168)


if __name__ == "__main__":
    main()


"""Run the complete AI Financial Intelligence pipeline."""

import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"


# ============================================================
# PIPELINE CONFIGURATION
# ============================================================

STEPS = [
    (
        "Collecting financial news",
        "scrapers.news_scraper",
        ["news_raw.csv"],
    ),
    (
        "Analysing headlines with FinBERT",
        "sentiment.finbert_sentiment",
        ["news_scored.csv"],
    ),
    (
        "Downloading stock and crypto prices",
        "market_data.price_scraper",
        ["market_prices.csv"],
    ),
    (
        "Filtering financial news quality",
        "news_quality_filter",
        ["news_quality_report.csv"],
    ),
    (
        "Discovering market narratives",
        "narrative_engine",
        ["narratives.csv", "narrative_articles.csv"],
    ),
    (
        "Analysing publisher and source intelligence",
        "source_intelligence",
        ["source_intelligence.csv"],
    ),
    (
        "Validating financial events",
        "event_validation",
        [
            "validated_articles_v4.csv",
            "validated_narratives_v4.csv",
        ],
    ),
    (
        "Analysing event market impact",
        "event_impact_engine",
        ["event_impact_report.csv"],
    ),
    (
        "Ranking financial event intelligence",
        "event_intelligence_ranking",
        ["event_intelligence_ranking.csv"],
    ),
]


# ============================================================
# HELPERS
# ============================================================

def format_duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}m {seconds}s"


def print_header(title):
    print("\n" + "=" * 70, flush=True)
    print(title, flush=True)
    print("=" * 70, flush=True)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    pipeline_start = time.perf_counter()
    total_steps = len(STEPS)

    completed_steps = []
    updated_files = []

    print_header("AI FINANCIAL INTELLIGENCE PIPELINE")

    print(
        f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}",
        flush=True,
    )
    print(f"Total stages: {total_steps}", flush=True)
    print(f"Project: {PROJECT_ROOT}", flush=True)

    for index, (description, module, outputs) in enumerate(
        STEPS, start=1
    ):

        print_header(
            f"[{index}/{total_steps}] {description}"
        )

        print(f"Module: {module}", flush=True)

        step_start = time.perf_counter()

        # Record existing output timestamps.
        previous_timestamps = {}

        for filename in outputs:
            path = DATA_DIR / filename

            previous_timestamps[filename] = (
                path.stat().st_mtime_ns
                if path.exists()
                else None
            )

        # Execute the engine using the active Python environment.
        try:
            result = subprocess.run(
                [sys.executable, "-u", "-m", module],
                cwd=PROJECT_ROOT,
                check=False,
            )

        except OSError as error:
            print_header("PIPELINE EXECUTION FAILED")
            print(f"Failed module: {module}", flush=True)
            print(f"Error: {error}", flush=True)
            return 1

        elapsed = time.perf_counter() - step_start

        # Stop immediately if an engine fails.
        if result.returncode != 0:

            print_header("PIPELINE FAILED")

            print(f"Failed stage: {description}", flush=True)
            print(f"Failed module: {module}", flush=True)
            print(f"Exit code: {result.returncode}", flush=True)
            print(
                f"Completed stages: {len(completed_steps)}"
                f"/{total_steps}",
                flush=True,
            )

            print(
                "Remaining stages were not executed.",
                flush=True,
            )

            return result.returncode

        # Verify expected output files.
        for filename in outputs:

            path = DATA_DIR / filename

            if not path.exists() or path.stat().st_size == 0:

                print_header("OUTPUT VALIDATION FAILED")

                print(
                    f"Missing or empty output: {filename}",
                    flush=True,
                )

                return 1

            current_timestamp = path.stat().st_mtime_ns

            if current_timestamp == previous_timestamps[filename]:

                print(
                    f"WARNING: {filename} was not rewritten.",
                    flush=True,
                )

            else:

                updated_files.append(filename)

                print(
                    f"Updated: {filename} "
                    f"({path.stat().st_size:,} bytes)",
                    flush=True,
                )

        completed_steps.append(
            (description, elapsed)
        )

        print(
            f"\nStage completed in {format_duration(elapsed)}",
            flush=True,
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    total_elapsed = time.perf_counter() - pipeline_start

    print_header("ALL PIPELINE STEPS COMPLETED SUCCESSFULLY!")

    print(
        f"Completed stages: {len(completed_steps)}/{total_steps}",
        flush=True,
    )

    print(
        f"Total execution time: {format_duration(total_elapsed)}",
        flush=True,
    )

    print("\nSTAGE EXECUTION SUMMARY:", flush=True)

    for index, (description, elapsed) in enumerate(
        completed_steps, start=1
    ):

        print(
            f"  {index}. {description}: "
            f"{format_duration(elapsed)}",
            flush=True,
        )

    print("\nUPDATED DATASETS:", flush=True)

    for filename in updated_files:
        print(f"  data/{filename}", flush=True)

    print(
        f"\nFiles rewritten: {len(updated_files)}",
        flush=True,
    )

    print(
        f"Finished: {datetime.now():%Y-%m-%d %H:%M:%S}",
        flush=True,
    )

    print("=" * 70, flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())

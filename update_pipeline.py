
"""Run the complete AI Financial Intelligence pipeline."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from market_data.providers import live_update_blocker
from pipeline_io import SCHEMAS, copy_atomic, keys, read_checked, require, save_json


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

@contextmanager
def pipeline_lock(root):
    """OS locks expire even when the orchestrator crashes."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pipeline.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BlockingIOError("Cannot acquire pipeline lock; check active runs") from exc
        yield


def reconcile(frames):
    def match(left, right, fields):
        require(keys(frames[left], fields) == keys(frames[right], fields),
                f"{right}: inconsistent with {left}")

    match("news_raw", "news_scored", "asset url title")
    match("news_scored", "news_quality_report", "asset url title")
    articles = frames["narrative_articles"]
    quality = frames["news_quality_report"]
    kept = quality.loc[quality.quality_status == "Keep"]
    require(set(articles.article_key) <= set(kept.url), "Unexpected narrative article")
    require(keys(articles, "article_key title") <= keys(kept, "url title"), "Narrative title mismatch")
    counts = articles.loc[articles.narrative_id != -1].groupby("narrative_id").size()
    require(counts.to_dict() == frames["narratives"].set_index("narrative_id").article_count.to_dict(),
            "Narrative coverage mismatch")
    for name in ("source_intelligence", "validated_articles_v4"):
        match("narrative_articles", name, "article_key narrative_id assets")
    validated = frames["validated_articles_v4"]
    ids = set(frames["validated_narratives_v4"].narrative_id)
    require(ids <= set(counts.index), "Unknown validated narrative")
    counted = validated.loc[validated.article_counted.astype(str).str.lower().eq("true")
                            & validated.narrative_id.isin(ids)]
    require(counted.groupby("narrative_id").size().to_dict() ==
            frames["validated_narratives_v4"].set_index("narrative_id").article_count.to_dict(),
            "Validated coverage mismatch")
    expected = {(row.narrative_id, asset.strip()) for row in counted.itertuples()
                for asset in row.assets.split(",")}
    require({i for i, _ in expected} == ids and
            expected == keys(frames["event_impact_report"], "narrative_id asset"),
            "Missing or unexpected event-asset records")
    match("event_impact_report", "event_intelligence_ranking", "narrative_id asset")


def record(root, state):
    save_json(root / "runs" / state["id"] / "status.json", state)
    save_json(root / "pipeline_status.json", state)


def recover(root):
    status = root / "pipeline_status.json"
    if not status.exists():
        return
    state = json.loads(status.read_text(encoding="utf-8"))
    if state["status"] not in ("publishing", "running"):
        return
    run = root / "runs" / state["id"]
    if state["status"] == "publishing":
        for name in SCHEMAS:
            backup = run / "previous" / name
            if backup.exists():
                copy_atomic(backup, root / name)
            elif (root / name).exists():
                (root / name).replace(run / ("unpublished-" + name))
    state.update(status="failed", finished=now(), error=state.get("error", "Interrupted run"))
    record(root, state)


def now():
    return datetime.now().astimezone().isoformat()


def execute(root):
    recover(root)
    if blocker := live_update_blocker():
        print(blocker, flush=True)
        return 2
    run_id = uuid4().hex
    run = root / "runs" / run_id
    stage = run / "stage"
    stage.mkdir(parents=True)
    state = dict(id=run_id, started=now(), status="running", completed=[], rows={})
    record(root, state)
    env = dict(os.environ, MARKETLENS_STAGE_DIR=str(stage), MARKETLENS_PREVIOUS_DIR=str(root))
    frames = {}
    try:
        for index, (description, module, outputs) in enumerate(STEPS, 1):
            state["stage"] = module
            record(root, state)
            print(f"[{index}/{len(STEPS)}] {description}", flush=True)
            started = time.perf_counter()
            for name in outputs:
                require(not (stage / name).exists(), f"Stale output: {name}")
            stage_time = (run / "status.json").stat().st_mtime_ns
            subprocess.run([sys.executable, "-u", "-m", module], cwd=PROJECT_ROOT,
                           env=env, check=True)
            for name in outputs:
                path = stage / name
                require(path.is_file() and path.stat().st_mtime_ns >= stage_time,
                        f"Missing or stale output: {name}")
                frame = read_checked(path, prior=root / name)
                frames[path.stem] = frame
                state["rows"][name] = len(frame)
            state["completed"].append(dict(module=module, seconds=round(time.perf_counter()-started, 3)))

        reconcile(frames)
        state["stage"] = "publication"
        for name in SCHEMAS:
            if (root / name).exists():
                copy_atomic(root / name, run / "previous" / name)
        state["status"] = "publishing"
        record(root, state)
        for name in SCHEMAS:
            copy_atomic(stage / name, root / name)
        state.update(status="success", finished=now())
        record(root, state)
    except BaseException as exc:
        # The durable status determines whether publication needs rolling back.
        recover(root)
        state.update(status="failed", finished=now(), error=type(exc).__name__)
        if isinstance(exc, subprocess.CalledProcessError):
            state["exit_code"] = exc.returncode
        record(root, state)
        raise
    print(f"All stages completed successfully. Run {run_id}", flush=True)
    return 0


def main():
    try:
        with pipeline_lock(DATA_DIR):
            return execute(DATA_DIR)
    except Exception as exc:
        print(f"Pipeline failed: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

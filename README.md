# MarketLens AI

**Financial Event & Market Intelligence Platform — V1.0**

MarketLens AI is a local, retrospective financial research platform that combines financial natural language processing, semantic clustering, source analysis and market reaction measurements. Rather than simply counting positive and negative headlines, it identifies candidate narratives, examines supporting coverage and explores subsequent price movements.

## Features

- Google News RSS collection and incremental FinBERT headline sentiment scoring.
- Daily prices from Yahoo Finance via yfinance for seven US stocks and the S&P 500, with Kraken Spot REST for five cryptocurrencies. Live collection is on hold.
- Rule-based news quality and asset relevance filtering (Keep / Review / Exclude).
- Semantic narrative discovery using MiniLM embeddings and DBSCAN.
- Publisher classification, attribution and duplicate-aware coverage.
- Heuristic event validation and explainable event intelligence ranking.
- Event-window returns, volume, range, volatility and S&P 500 benchmark comparisons for US stocks.
- Seven-page Streamlit dashboard with pipeline execution and dataset health checks.
- Experimental semantic asset relevance audit, kept separate from production filtering.

## Dashboard Preview

This **15 December 2026 offline dashboard demonstration** shows six MarketLens AI V1.0 pages using saved datasets with live updates disabled.

### Market Overview

Compare headline sentiment across the 12 tracked assets. The charts show how often FinBERT classified headlines as positive, neutral or negative and how average sentiment varied by asset.

![Market Overview showing headline sentiment counts and average FinBERT scores by asset](docs/screenshots/Market%20Overview.png)

### Event Intelligence

Filter ranked event candidates by asset, intelligence tier or credibility. The table combines retrospective evidence scores with observed returns and flags incomplete market windows.

![Event Intelligence showing ranking filters, market coverage warnings and ranked candidates](docs/screenshots/Event%20Intelligence.png)

### Narrative Radar

Scan the latest matched news and market observations for each asset. The radar highlights unusual changes in headline volume or sentiment and shows where sentiment and price movements diverge.

![Narrative Radar comparing headline activity, sentiment and daily returns across assets](docs/screenshots/Narrative%20Radar.png)

### Asset Explorer

Select an asset and time range to examine closing prices alongside headline sentiment. This view shows one month of Apple share prices and the percentage change over that period.

![Asset Explorer showing the one-month AAPL closing price chart and period return](docs/screenshots/Asset%20Explorer.png)

### Data Quality

Compare how many headlines the filter kept, marked for review or excluded for each asset. The breakdown below the chart explains the most common filtering decisions.

![Data Quality showing stacked bars of filtering decisions by asset and a table of reasons](docs/screenshots/Data%20Quality.png)

### System Health

Check dataset availability and freshness, then review execution logs from the latest dashboard-triggered pipeline run. The pipeline validates file schemas, asset coverage and price history before publishing updates, preserving the previous datasets if validation fails.

![System Health showing dataset availability, modification times and validation status](docs/screenshots/System%20Health.png)

## Architecture

```mermaid
flowchart TD
    A[Google News RSS] --> B[FinBERT sentiment]
    B --> D[News quality filter]
    D --> E[Semantic narrative discovery]
    E --> F[Source intelligence]
    F --> G[Event validation]
    C[Historical market data] --> H[Event impact analysis]
    G --> H
    H --> I[Event intelligence ranking]
    I --> J[Streamlit dashboard]
    D --> J
    C --> J
    D -. Experimental audit .-> K[Semantic relevance audit]
```

## Tracked instruments

| Category | Symbols |
| --- | --- |
| US equities | AAPL, AMZN, GOOGL, META, MSFT, NVDA, TSLA |
| Cryptocurrencies | BTC, ETH, SOL, DOGE, XRP |
| Comparison benchmark | S&P 500 (^GSPC) |

## Release verification

**15 December 2026 ? Feature-frozen, pending live acceptance.** The nine-stage pipeline has not passed a live acceptance run. The dashboard can inspect private saved files offline.

| Check | Result |
|---|---|
| Offline regression suite | 31/31 passed on Windows (21 existing and 10 Kraken tests) |
| Streamlit AppTest | All seven pages rendered against saved data without exceptions or error messages. This checks page execution, not visual layout. |
| Private production snapshot | 10/11 CSVs passed individual validation. The legacy Yahoo market file lacks 13 December UTC across all five cryptocurrencies. Full reconciliation remains pending. |
| Dashboard safeguards | 10 saved events hidden because completed observations could not be verified. Four displayed events lack sufficient follow-up. The semantic audit predates the quality report. |
| Earlier isolated provider test | 3,833 completed rows including 1,825 crypto observations. Production files remain unchanged. |

### Market data and limitations

Yahoo Finance supplies adjusted stock and benchmark histories. Kraken supplies BTC, ETH, SOL, DOGE and XRP in USD under the existing internal tickers. Each crypto series requires 365 consecutive completed UTC days. The collector excludes the live candle and rejects incomplete responses after bounded request handling. It never fills gaps with Yahoo candles. Rows record `data_provider`, `volume_unit` and `collection_started_utc`.

Kraken volume counts base coins traded on the specific USD pair. Changes in this series can differ substantially from broader market volume changes. Across matched dates, daily return correlations were at least 0.9996. Three of 165 event classifications changed, with no intelligence tier changes and the same ten top-ranked members. These results cover one snapshot. See the [isolated comparison](docs/kraken-v1-review.md).

### Collection permissions

Keep raw files and reports private. Leave the Kraken switch unset pending clearance. The dashboard disables live updates while keeping offline navigation and reload available. The command-line pipeline exits with code 2 before starting any stage when the switch is missing or differs from `1`. Existing interrupted-run recovery still runs under the pipeline lock. A blocked request creates no new run.

For Australian users, [Yahoo terms](https://legal.yahoo.com/au/en/yahoo/terms/otos/index.html) require express prior permission for automated collection for any purpose. [Kraken terms, section 9](https://www.kraken.com/au/legal/global-terms) restrict automated extraction and require written consent for third-party applications interacting with covered content. The [API guidance](https://docs-legacy.kraken.com/api/docs/guides/global-intro/) does not establish an educational exemption for this workflow. Confirm automated access, retention and processing before activation. Review display rights separately before sharing screenshots or outputs.

## Development snapshot

Local files inspected on **14 December 2026**. Counts describe the saved archive before dashboard filtering. File presence alone does not establish completeness or analytical accuracy.

| Metric | Value |
| --- | ---: |
| Asset-headline records | 8,423 |
| Quality-filtered records | 5,645 |
| Records retained for review | 1,723 |
| Excluded records | 1,055 |
| Unique narrative articles | 5,517 |
| Discovered narratives | 136 |
| Evaluated narratives | 132 |
| Event-asset records | 165 |
| Market price observations (including benchmark) | 3,833 |
| Production CSVs present | 11/11 |

## Getting started

Verified on Windows with Python 3.13.2. Other platforms, first-time model downloads and live end-to-end processing in the clean environment remain unverified. Internet access is needed for installation, news and price collection, and the first download of pretrained models.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -B -m unittest discover -s tests -v
```

The optional `requirements-lock.txt` records the development environment's installed versions; it is not a cross-platform lockfile. Review it before using it on another system.

The nine production stages use public feeds and do not load `.env`. See `config.py` for asset aliases. Never commit real credentials.

### Provider activation

First confirm [collection permissions](#collection-permissions) for both Yahoo Finance and Kraken, including local retention and processing. The switch records operator intent and cannot grant permission. After clearance, stop any running dashboard and set the variable in the same PowerShell session that launches the application. Choose one entry point.

```powershell
$env:MARKETLENS_KRAKEN_ENABLED = "1"
streamlit run dashboard/app.py
# Alternatively, run the pipeline directly from this shell
# python update_pipeline.py
```

To return to offline mode, stop Streamlit, clear the session variable and restart the dashboard. A stage or validation failure before publication leaves the saved datasets unchanged.

```powershell
Remove-Item Env:MARKETLENS_KRAKEN_ENABLED -ErrorAction SilentlyContinue
streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Generated CSVs are intentionally excluded from version control. A new installation collects its own data and will not immediately reproduce the historical snapshot above.

Optional audit:

```powershell
python semantic_relevance_audit.py
```

The audit writes recommendations to `data/semantic_relevance_audit.csv` without changing production filtering. Similarity scores are not probabilities. Rerun after updates if current audit results are needed.

## Automated pipeline

| Stage | Module |
| ---: | --- |
| 1 | `scrapers.news_scraper` |
| 2 | `sentiment.finbert_sentiment` |
| 3 | `market_data.price_scraper` |
| 4 | `news_quality_filter` |
| 5 | `narrative_engine` |
| 6 | `source_intelligence` |
| 7 | `event_validation` |
| 8 | `event_impact_engine` |
| 9 | `event_intelligence_ranking` |

### Running and recovering a pipeline update

After provider clearance and activation, the entry points are `python update_pipeline.py` and the dashboard update button. Both use the same local OS lock. An overlapping invocation exits with an error and leaves the active run's status alone. Running individual modules bypasses the generation lock. Do not run those modules alongside an update.

Each run writes to a fresh `data/runs/<id>/stage/` directory. The pipeline validates all eleven CSVs before publication. Missing, stale, malformed or empty outputs, incomplete price histories and inconsistent article or event keys fail the run. A first collection without enough news for any validated events will therefore fail. The staged CSVs remain available for inspection.

Market validation expects the configured one-year daily feed. It requires at least 358 days between the first and last observations, matching US stock and S&P 500 dates, continuous crypto dates and endpoints within five calendar days across markets. A rolling window may advance its start by the end-date change plus four calendar days. These checks cannot detect every provider error, including identical stale responses across feeds.

- Read `data/pipeline_status.json` for the latest run and `data/runs/<id>/status.json` for its history, stage durations, output counts and failure stage. A run marked `success` retains its validated CSVs under `stage/`.
- Before publication, the pipeline saves the existing files under `data/runs/<id>/previous/`. Each live file is replaced atomically. Readers may briefly see different generations during the multi-file swap. Reload the dashboard after completion.
- Failed publication triggers rollback. After a crash, the next pipeline invocation recovers an interrupted publication before starting another run. If a file is locked, close the application holding it and retry. Keep the run directory and status file together until recovery succeeds.
- For manual recovery, stop writers, preserve a separate copy of the live files and restore all eleven CSVs from one successful run's `stage/` directory. Individual module writes keep prior versions in `data/backups/<id>/`. Run directories and backups are local, ignored by Git and retained without automatic pruning. Monitor disk usage and keep independent backups.

Run the offline regression suite from the repository root with `python -B -m unittest discover -s tests -v`. The tests use temporary data and require no model downloads.

## Dashboard workspace

| Page | Purpose |
| --- | --- |
| Market Overview | Headline sentiment, asset summaries and top event candidates |
| Event Intelligence | Ranked candidates, evidence, score components and market reactions |
| Narrative Radar | Semantic clusters and descriptive attention/sentiment anomalies |
| Asset Explorer | Historical prices, daily sentiment, correlation and headline exploration |
| Data Quality | Filtering decisions and experimental audit results |
| System Health | Dataset availability, freshness and pipeline execution logs |
| Methodology | Architecture, scoring and analytical limitations |

## Methodology

### Financial NLP and narrative discovery

`ProsusAI/finbert` classifies headlines as positive, neutral or negative. Signed sentiment scores use positive confidence, negative confidence or zero for neutral headlines. These scores describe headline tone, not expected asset returns.

Only Keep records enter production narrative discovery. `sentence-transformers/all-MiniLM-L6-v2` produces semantic embeddings, clustered using cosine-distance DBSCAN (epsilon 0.20, minimum samples 3). Unclustered articles are retained in the analytical dataset rather than forced into a narrative. Cluster names are generated keywords, not verified event titles.

### Source intelligence and event validation

Publisher categories and attributed origins provide coverage context. Exact duplicates and likely syndicated copies are handled to reduce repeated coverage. Publisher diversity does not prove independent ownership or factual reliability.

| Validation component | Maximum points |
| --- | ---: |
| Coverage | 25 |
| Publisher diversity | 20 |
| Recency | 20 |
| Sentiment consistency | 10 |
| Event specificity | 15 |
| Source evidence | 10 |
| Total | 100 |

### Market reaction analysis

US stock event dates use New York local publication times: pre-market news maps to the same available session, while during-market and after-market news map to the next available session. Cryptocurrency events use the next UTC daily observation. Event-day returns measure baseline close to event-session close; subsequent 1, 3 and 7 observation returns start from the event-session close. For US stocks, excess returns subtract the matching S&P 500 return. Cryptocurrency returns have no S&P 500 adjustment. Volume and range changes use a preceding 20-observation baseline; volatility-adjusted returns are descriptive rather than significance tests.

### Evidence timing and completed observations

Event Intelligence shows the first and last counted publications in UTC and their elapsed duration for both the full narrative and the selected asset. A multi-asset headline can support several assets. Full-narrative sentiment and event credibility are retrospective and can include coverage published after the measured reaction.

Evidence flags compare publication timestamps with the actual third and seventh post-event closes. The third observation supplies the ranking return. The seventh completes the displayed window. A publication exactly at the close is included in the window. A missing endpoint is pending. Flags do not remove later headlines or turn the analysis into a backtest.

The price archive retains Yahoo sessions and completed Kraken daily rows. Market analysis uses bars closed by the start of collection. Crypto days end at the next UTC midnight. US stocks and the S&P 500 use 16:00 New York time, conservatively delaying recognition on early-close days. Older CSVs use file modification time as an estimate, which copying or editing can change. The dashboard hides saved events whose observations cannot be confirmed and keeps original rank numbers.

**Scoring inputs can change.** An unfinished bar can postpone the event session or remove the third or seventh observation. Below three completed post-event observations, market reaction and alignment are unavailable. Available weights are renormalised. With three through six observations the reaction can be scored while the full window remains partial. Scores and ranks can therefore change on rebuild without a formula change.

Raw returns measure the asset alone. For US stocks, return magnitude uses the asset return minus the S&P 500 return over the same dates. Crypto uses raw returns. Volatility adjustment uses raw returns. Sentiment alignment compares the sign of the counted asset-specific mean sentiment across the entire narrative with the raw three-observation return, even if the excess return points the other way.

### Event intelligence ranking

| Component | Weight |
| --- | ---: |
| Event credibility | 50% |
| Source strength | 15% |
| Observed market reaction | 25% |
| Sentiment alignment | 10% |

Missing components are omitted and available weights renormalised. Validation scores below 35 cap intelligence scores at 44.9; those below 50 cap scores at 54.9. Three post-event observations can support a reaction score, while seven are needed for a complete window. Score coverage and window completeness are reported separately.

## Evaluation and limitations

- Clusters, publisher counts, credibility and mean sentiment use the full retained archive. Later evidence can change how an earlier event is described. The timing flags reveal some of this look-ahead bias but cannot reconstruct what was knowable at publication.
- The quality engine reported 28/28 rule self-tests passed. These do not establish classification accuracy on unseen headlines.
- An earlier semantic audit of 1,237 uncertain records recommended 169 as likely relevant and 98 as likely irrelevant, leaving 970 uncertain. Manual inspection found false exclusions; the audit is advisory only.
- The 8,322-record pipeline snapshot preceding the final dashboard run reported 81.3% unclustered articles and a silhouette score of 0.312. Clustering quality and relevance require further labelled evaluation.
- RSS coverage is incomplete and headline-only classification lacks article context. Ambiguous tickers, publisher suffixes and duplicated coverage can distort results.
- Daily bars can be incomplete and cannot isolate intraday reactions. Small news samples and overlapping event windows limit interpretation.
- Retrospective ranking incorporates subsequent market returns and is not a prospective prediction model. Historical point-in-time backtesting, out-of-sample validation and causal identification have not been completed.
- Source data and models are subject to their providers' terms. Review applicable terms before redistributing datasets or deploying publicly.

## V2 roadmap

These are proposed research and engineering priorities beyond the V1.0 freeze.

1. Build labelled relevance and event datasets to measure false exclusions, duplicate handling and clustering quality.
2. Separate recurring events over time and improve narrative names. Preserve when each article and price first became available.
3. Evaluate point-in-time historical reconstruction and out-of-sample backtesting with explicit evidence cutoffs and completed market sessions.
4. Assess additional source coverage, redistribution permissions, reproducibility across platforms and deployment safeguards.

## Technology stack

Python, pandas, NumPy, PyTorch, Hugging Face Transformers, Sentence Transformers, scikit-learn, yfinance, Plotly and Streamlit.

## Data and model references

- [Google News](https://news.google.com/)
- [yfinance](https://github.com/ranaroussi/yfinance)
- [FinBERT](https://huggingface.co/ProsusAI/finbert)
- [MiniLM sentence embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Streamlit](https://streamlit.io/)

**Research disclaimer:** This project is for educational and exploratory research. Event candidates are not independently verified facts, observed market associations do not establish causation, and scores are not investment recommendations or validated forecasts.

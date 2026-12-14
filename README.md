# MarketLens AI

**Financial Event & Market Intelligence Platform — V1.0**

MarketLens AI is a local, retrospective financial research platform that combines financial natural language processing, semantic clustering, source analysis and market reaction measurements. Rather than simply counting positive and negative headlines, it identifies candidate narratives, examines supporting coverage and explores subsequent price movements.

## Features

- Google News RSS collection and incremental FinBERT headline sentiment scoring.
- Historical daily stock and cryptocurrency data via yfinance.
- Rule-based news quality and asset relevance filtering (Keep / Review / Exclude).
- Semantic narrative discovery using MiniLM embeddings and DBSCAN.
- Publisher classification, attribution and duplicate-aware coverage.
- Heuristic event validation and explainable event intelligence ranking.
- Event-window returns, volume, range, volatility and S&P 500 benchmark comparisons for US stocks.
- Seven-page Streamlit dashboard with pipeline execution and dataset health checks.
- Experimental semantic asset relevance audit, kept separate from production filtering.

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

## Development snapshot

Local run on **14 December 2026**. These are observed dataset counts, not accuracy or investment performance metrics. Results change with subsequent updates.

| Metric | Value |
| --- | ---: |
| Asset-headline records | 8,376 |
| Quality-filtered records | 5,617 |
| Records retained for review | 1,720 |
| Excluded records | 1,039 |
| Unique filtered articles | 5,490 |
| Discovered narratives | 136 |
| Evaluated narratives | 132 |
| Event-asset records | 165 |
| Market price observations (including benchmark) | 3,833 |
| Available production datasets | 11/11 |

## Getting started

Developed locally on Windows with Python 3.13. Other platforms and fresh installations have not yet been acceptance-tested. Internet access is needed to collect news and prices and download pretrained models on the first run.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

The optional `requirements-lock.txt` records the development environment's installed versions; it is not a cross-platform lockfile. Review it before using it on another system.

Inspect `.env.example` and `config.py` for local configuration. If needed, copy `.env.example` to `.env` and populate only the settings required by your workflow. Never commit real credentials.

Generate the local datasets:

```powershell
python update_pipeline.py
```

Launch the dashboard:

```powershell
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

The orchestrator runs stages sequentially, checks output availability and reports failures and execution times.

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

### Event intelligence ranking

| Component | Weight |
| --- | ---: |
| Event credibility | 50% |
| Source strength | 15% |
| Observed market reaction | 25% |
| Sentiment alignment | 10% |

Missing components are omitted and available weights renormalised. Validation scores below 35 cap intelligence scores at 44.9; those below 50 cap scores at 54.9. Three post-event observations can support a reaction score, while seven are needed for a complete window. Score coverage and window completeness are reported separately.

## Evaluation and limitations

- Local production pipeline execution completed successfully across nine stages; all seven dashboard pages were visually checked before final styling changes. Full interaction and clean-install tests remain outstanding.
- The quality engine reported 28/28 rule self-tests passed. These do not establish classification accuracy on unseen headlines.
- An earlier semantic audit of 1,237 uncertain records recommended 169 as likely relevant and 98 as likely irrelevant, leaving 970 uncertain. Manual inspection found false exclusions; the audit is advisory only.
- The 8,322-record pipeline snapshot preceding the final dashboard run reported 81.3% unclustered articles and a silhouette score of 0.312. Clustering quality and relevance require further labelled evaluation.
- RSS coverage is incomplete and headline-only classification lacks article context. Ambiguous tickers, publisher suffixes and duplicated coverage can distort results.
- Daily bars can be incomplete and cannot isolate intraday reactions. Small news samples and overlapping event windows limit interpretation.
- Retrospective ranking incorporates subsequent market returns and is not a prospective prediction model. Historical point-in-time backtesting, out-of-sample validation and causal identification have not been completed.
- Source data and models are subject to their providers' terms. Review applicable terms before redistributing datasets or deploying publicly.

## Future work

Labelled relevance and event evaluation, improved narrative naming and clustering, point-in-time historical backtesting, additional source coverage and deployment testing.

## Technology stack

Python, pandas, NumPy, PyTorch, Hugging Face Transformers, Sentence Transformers, scikit-learn, yfinance, Plotly and Streamlit.

## Data and model references

- [Google News](https://news.google.com/)
- [yfinance](https://github.com/ranaroussi/yfinance)
- [FinBERT](https://huggingface.co/ProsusAI/finbert)
- [MiniLM sentence embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Streamlit](https://streamlit.io/)

**Research disclaimer:** This project is for educational and exploratory research. Event candidates are not independently verified facts, observed market associations do not establish causation, and scores are not investment recommendations or validated forecasts.

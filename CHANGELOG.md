# MarketLens AI changelog

## V1.0.0 · Unreleased

Verification date: 14 December 2026. Feature development is frozen. Live acceptance remains pending.

### Phase 1 · Data integrity and pipeline reliability

- News collection now stops when an existing archive cannot be read or validated, or when the raw archive is missing alongside scored history. Replacement files must retain historical asset–URL keys.
- FinBERT reuses a cached prediction only when the asset, URL and headline match and the required prediction fields are present.
- The price collector rejects partial downloads, missing instruments, missing benchmark sessions, truncated histories and gaps in daily crypto coverage.
- The nine stages write to an isolated run directory. The pipeline checks freshness, schemas, record counts and relationships across eleven CSVs before publication.
- A local OS lock prevents overlapping pipeline runs. Per-run status files record progress and failures. The pipeline backs up the previous files before publishing and restores them after a failed swap or on restart after an interruption.
- Individual CSV replacements are atomic. During publication a reader can briefly see files from different runs. Backups and run directories are retained locally.
- Production configuration no longer loads `.env` automatically. The public-feed workflow requires no project credentials.

### Phase 2 · Analytical transparency

- Event Intelligence shows publication dates, duration and counted evidence separately for the full narrative and the selected asset. Flags identify articles published after the third and seventh post-event closes. A reset button clears the event filters.
- The dashboard and methodology distinguish retrospective credibility and sentiment, raw returns, S&P 500 excess returns and the raw return used for sentiment alignment.
- Price collection records its start time. Market analysis excludes unfinished bars. Older files use their modification time as an estimate. The dashboard hides saved events whose observation counts cannot be verified against completed bars.
- Scoring formulas, weights and thresholds are unchanged. Fewer than three completed post-event observations leave reaction and alignment unavailable. Existing available-component weighting can therefore produce different scores and ranks.

### Verification and open issue

The offline suite passed all 21 tests. All seven dashboard pages opened with empty and populated temporary datasets. See the [verification notes](README.md#release-verification) for scope and limitations.

Yahoo Finance returned null daily price and volume fields for BTC, ETH, SOL, DOGE and XRP on 13 December 2026 UTC. The saved history still lacks those observations. No prices were filled or substituted. A complete provider response and a successful live pipeline run are still required for acceptance.

# V1.0 Kraken integration review, 15 December 2026

## Activation and data contract

Pending approval. MARKETLENS_KRAKEN_ENABLED=1 was set only in temporary test processes.
With the switch unset the edited collector rejects crypto requests and a normal
market refresh fails without publishing a replacement. There is no Yahoo crypto fallback.
Do not enable production collection or publish the portfolio until rights are confirmed.

Yahoo Finance supplies seven adjusted equity histories and ^GSPC. Kraken supplies
BTC, ETH, SOL, DOGE and XRP spot USD pairs. Preserve the internal ASSET-USD identifiers.
Each row carries data_provider, volume_unit and the shared collection_started_utc.
Kraken Volume is base coins traded on that pair. It is exchange-specific and must
never be spliced into Yahoo's broader USD-volume series. Replace the entire window
together and recompute reports after approval.

The [Kraken OHLC endpoint](https://docs.kraken.com/api-reference/market-data/get-ohlc-data)
is called sequentially at interval 1440 with no credentials. Require today's UTC
trailer, discard it and require exactly the preceding 365 daily timestamps in order.
A collection crossing midnight may fail safely and require a new run.
Three attempts maximum per pair, 5 s connect and 15 s read timeouts, waits of
1.1, 2 and 4 seconds. HTTP 429 and 5xx retries respect additional numeric
Retry-After up to 30 seconds. Longer or unrecognized instructions stop that pair.
See [public limits](https://support.kraken.com/ca/articles/206548367-what-are-the-api-rate-limits-)
and [base-volume definition](https://docs.kraken.com/exchange/api-reference/spot-websocket-v2/ohlc).

## Isolated verification

31 unittest cases passed (21 existing, 10 Kraken). Two live comparisons produced
the same results. Temporary stage and Yahoo cache directories were used. The prior
directory pointed to production for read-only history checks. The proposed CSV
passed write_csv validation and completed_prices retained all 3,833 rows.
Each Yahoo instrument had 251 sessions. Each Kraken asset had 365 completed bars
from 15 December 2025 through 14 December 2026, including 13 December.

Recomputed the unchanged impact and ranking scripts with the same validated
articles and narratives in three temporary directories. The baseline retained the
saved Yahoo file's modification time for legacy completion checks (3,828 completed
rows). The matched diagnostic kept baseline equities and used only Kraken dates
shared with completed baseline crypto, recalculating daily returns. This shorter
diagnostic is for analysis only. The full candidate used fresh data for all assets.
No scoring, threshold or validation changes. No production publication test.

### Matched daily observations

363 common dates per asset from 15 December 2025 through 12 December 2026.
362 consecutive percentage changes per asset. Gaps are median absolute differences
in percentage points (pp). Volatility is sample standard deviation of daily returns,
unannualized. Volume changes compare each provider's own units.

| Asset | Return gap pp | Return correlation | Yahoo volatility % | Kraken volatility % | Volume change gap pp |
|---|---:|---:|---:|---:|---:|
| BTC | 0.0252 | 0.9998 | 2.5580 | 2.5495 | 15.9226 |
| ETH | 0.0288 | 0.9998 | 3.2174 | 3.2196 | 18.3512 |
| SOL | 0.0563 | 0.9996 | 3.3449 | 3.3514 | 15.8946 |
| DOGE | 0.0556 | 0.9996 | 3.5257 | 3.5209 | 21.2340 |
| XRP | 0.0478 | 0.9997 | 3.4073 | 3.4062 | 14.8295 |

### Event results

All runs preserved the same 165 narrative and asset keys (76 crypto, 89 equity).
On 74 comparable crypto three-observation windows the median absolute return
difference was 0.04477 pp (maximum 0.37201), and the volume-change difference
was 15.43034 pp (maximum 126.01915). Across 75 comparable crypto baselines
the median volatility difference was 0.01290 pp (maximum 0.09138).

| Changes from saved-data rerun | Matched dates | Fresh full refresh |
|---|---:|---:|
| Crypto / equity impact classifications | 3 / 0 | 4 / 3 |
| Crypto / equity impact statuses | 0 / 0 | 4 / 4 |
| Crypto / equity volatility-adjusted bands | 0 / 0 | 2 / 3 |
| Crypto / equity intelligence scores | 68 / 0 | 69 / 12 |
| Crypto / equity rank positions | 44 / 37 | 50 / 55 |
| Crypto / equity intelligence tiers | 0 / 0 | 0 / 2 |
| Top ten members retained | 10 | 10 |

Numeric change tolerance was 1e-8. Matched SOL narratives 43 and 45 moved
from low to moderate observed reaction. DOGE 23 moved from moderate to high.
The median absolute crypto score movement was 0.14359 points, maximum 1.29215.
Crypto ranks moved up to eight places. Unchanged equity scores moved up to
three positions in the combined ordering.

With fresh sessions XRP 81 became low and NVDA 39, NVDA 134 and GOOGL 103
became moderate after previously insufficient observations. NVDA 39 moved from
tier 2 to 3 and NVDA 134 from tier 5 to 4. The largest equity rank movement was
38 positions. The fresh run includes newer sessions and Yahoo revisions and
cannot isolate the provider effect. The comparison covers one snapshot only.

## Educational portfolio permissions

Assuming Australian residence, [Kraken's Australian terms](https://www.kraken.com/au/legal/global-terms)
identify Bit Trade for ordinary Australian use. The Our Content provisions
limit use to the user's own benefit and restrict copying and third-party sharing.
[Kraken's API guidance](https://docs-legacy.kraken.com/api/docs/guides/global-intro/)
expressly includes non-personal commercial use among uses requiring permission.
No blanket educational publication exception was identified. Public access
without a key does not establish redistribution rights.

Keep evaluation private. Ask marketdata@kraken.com for written confirmation
covering automated collection, local historical retention and transformation,
derived scores, public portfolio charts and screenshots, attribution and any
redistribution including downloadable CSVs. Describe the non-commercial audience
and intended refresh frequency. No permission has been obtained or requested.
[Yahoo Finance](https://help.yahoo.com/kb/account/SLN2310.html) prohibits
redistribution of its data. Clear Yahoo and underlying index rights separately.
Use synthetic data for public examples pending clearance.

"""MarketLens AI V1.0 — local financial intelligence research dashboard."""
from pathlib import Path
from datetime import datetime
import subprocess
import sys
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from market_data.providers import live_update_blocker
from market_windows import completed_prices, evidence_for_event, verified_windows

DATA_DIR = ROOT / "data"
SCORED_FILE = DATA_DIR / "news_scored.csv"
PRICE_FILE = DATA_DIR / "market_prices.csv"
RANKING_FILE = DATA_DIR / "event_intelligence_ranking.csv"
VALIDATED_ARTICLES_FILE = DATA_DIR / "validated_articles_v4.csv"
FILES = ["news_raw.csv", "news_scored.csv", "market_prices.csv", "news_quality_report.csv", "narratives.csv", "narrative_articles.csv", "source_intelligence.csv", "validated_articles_v4.csv", "validated_narratives_v4.csv", "event_impact_report.csv", "event_intelligence_ranking.csv"]
PAGES = ["Market Overview", "Event Intelligence", "Narrative Radar", "Asset Explorer", "Data Quality", "System Health", "Methodology"]
st.set_page_config(page_title="MarketLens AI", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
:root {--ml-accent:#38bdf8; --ml-border:rgba(148,163,184,.23);}
[data-testid="stAppViewContainer"] {background:#0b1220;color:#e2e8f0;}
[data-testid="stHeader"] {background:rgba(11,18,32,.92);}
.block-container, [data-testid="stMainBlockContainer"] {padding:2rem 2.5rem 3rem; max-width:none !important; width:100%;}
[data-testid="stMetric"] {background:linear-gradient(135deg,#142238,#111b2c);border:1px solid var(--ml-border);border-top:2px solid #38bdf8;border-radius:10px;padding:16px; min-height:100px;}
[data-testid="stMetricLabel"] {font-weight:500;color:#b8c8db;}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;color:#f1f5f9;}
[data-testid="stSidebar"] {background:#111c2e;border-right:1px solid var(--ml-border);}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:8px 12px;border-radius:7px;width:100%;margin:2px 0;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#213b53;border-left:3px solid #38bdf8;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#1b3047;}
[data-testid="stSidebar"] button[kind="primary"] {background:#036b91;border-color:#38bdf8;color:white;}
[data-testid="stDataFrame"] {border:1px solid var(--ml-border);border-radius:8px;}
h1,h2,h3 {letter-spacing:-.025em;}
@media(max-width:800px) {.block-container,[data-testid="stMainBlockContainer"] {padding:1rem;}}
@media print {.block-container {max-width:100%;padding:0;} [data-testid="stSidebar"] {display:none;}}
</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def cached_csv(path, modified, size):
    return pd.read_csv(path)

def read_data(name, required=(), optional=False):
    path = DATA_DIR / name
    try:
        stat = path.stat()
        frame = cached_csv(str(path), stat.st_mtime_ns, stat.st_size)
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        return frame.copy()
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        if not optional:
            st.warning(f"{name}: {exc}")
        return None

def show_table(frame, key, height=None):
    options = dict(use_container_width=True, hide_index=True)
    if height is not None:
        options["height"] = height
    if "url" in frame.columns:
        options["column_config"] = {"url": st.column_config.LinkColumn("Article", display_text="Open article")}
    st.dataframe(frame, **options)
    st.download_button("Download displayed data", frame.to_csv(index=False).encode("utf-8-sig"), file_name=f"{key}.csv", mime="text/csv", key=f"download_{key}")

def sentiment_chart(frame, label_col, count_col, title):
    colors = {"positive":"#16a34a", "neutral":"#94a3b8", "negative":"#dc2626"}
    fig = go.Figure(go.Bar(x=frame[label_col].str.title(), y=frame[count_col], marker_color=[colors.get(str(x).lower(), "#64748b") for x in frame[label_col]], text=frame[count_col].map(lambda n:f"{n:,}"), textposition="outside", cliponaxis=False))
    fig.update_layout(title=title, height=350, autosize=True, margin=dict(l=20,r=20,t=55,b=35), yaxis=dict(rangemode="tozero", range=[0,max(1,frame[count_col].max()*1.18)]), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def load_news():
    frame=read_data("news_scored.csv", ["asset","title","published_at","url","sentiment_label","sentiment_score"])
    if frame is None:
        return None
    frame["sentiment_score"]=pd.to_numeric(frame["sentiment_score"],errors="coerce")
    frame=frame.dropna(subset=["asset","sentiment_score"]).copy()
    frame["asset"]=frame["asset"].astype(str).str.upper()
    frame["sentiment_label"]=frame["sentiment_label"].astype(str).str.lower()
    frame=frame[frame["sentiment_label"].isin(["positive","neutral","negative"]) & frame["sentiment_score"].between(-1,1)].copy()
    if frame.empty:
        st.warning("No valid scored news records.")
        return None
    return frame

def choose_news():
    raw=load_news()
    if raw is None:
        return None
    scope=st.radio("News universe", ["Quality-filtered (Keep)", "Full scored archive"], horizontal=True, key="news_universe")
    if scope == "Full scored archive":
        st.caption("Archive includes rejected and uncertain records; descriptive raw-news statistics only.")
        return raw
    quality=read_data("news_quality_report.csv", ["asset","title","published_at","url","sentiment_label","sentiment_score","quality_status"])
    if quality is None:
        return None
    if (DATA_DIR/"news_quality_report.csv").stat().st_mtime_ns < SCORED_FILE.stat().st_mtime_ns:
        st.warning("Quality report predates scored archive. Run the full pipeline before interpreting these results.")
    quality=quality[quality["quality_status"].eq("Keep")].copy()
    quality["sentiment_score"]=pd.to_numeric(quality["sentiment_score"],errors="coerce")
    quality=quality.dropna(subset=["asset","sentiment_score"])
    quality["asset"]=quality["asset"].astype(str).str.upper()
    quality["sentiment_label"]=quality["sentiment_label"].astype(str).str.lower()
    quality=quality[quality["sentiment_label"].isin(["positive","neutral","negative"]) & quality["sentiment_score"].between(-1,1)]
    st.caption("Production universe: rule-based Keep records; uncertain and excluded records are not used. Counts are asset-headline records, not necessarily unique articles.")
    if quality.empty:
        st.info("No retained scored articles.")
        return None
    return quality
def clean_narrative_label(value):
    parts = [p.strip() for p in str(value).split("/") if p.strip()]
    unique = list(dict.fromkeys(parts))
    return " · ".join(unique) if unique else "Unnamed narrative"

def safe_number(row, column):
    """Return a numeric value or None."""
    value = row.get(column, pd.NA)

    if pd.isna(value):
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_number(value, suffix="", decimals=2):
    """Format optional numeric values safely."""
    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:+.{decimals}f}{suffix}" if suffix == "%" or not suffix and decimals > 0 else f"{value:.{decimals}f}{suffix}"


def parse_bool(value, default=False):
    """Parse booleans stored as CSV strings or native values safely."""
    if pd.isna(value):
        return default
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("true", "1", "yes", "y"):
            return True
        if cleaned in ("false", "0", "no", "n", ""):
            return False
        return default
    return bool(value)


def has_three_observations(row):
    """Check whether the event has sufficient post-event observations."""
    return parse_bool(row.get("market_observations_sufficient", False))


def checked_events(events):
    if events is None or events.empty:
        return events
    try:
        prices = completed_prices(pd.read_csv(PRICE_FILE), PRICE_FILE)
        checked = verified_windows(events, prices)
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"Cannot verify completed market observations. {exc}")
        return events.iloc[:0]
    if len(checked) < len(events):
        st.warning(f"Hidden {len(events)-len(checked)} saved event(s) with unfinished or "
                   "unverifiable observations. Rebuild the reports with completed bars. "
                   "Remaining ranks retain their original positions.")
    return checked


def reset_event_filters():
    st.session_state.update(event_asset_filter="All assets", event_tier_filter="All tiers",
                            event_credibility_filter="All levels")
    st.session_state.pop("selected_intelligence_event", None)


def evidence_details(articles, event):
    narrative, supporting = evidence_for_event(articles, event)
    for scope, rows in (("Full narrative", narrative), (event["asset"], supporting)):
        first, last = rows.published_at.min(), rows.published_at.max()
        if pd.notna(first):
            st.caption(f"{scope} - {len(rows)} counted articles - First {first:%Y-%m-%d %H:%M:%S} UTC "
                       f"- Last {last:%Y-%m-%d %H:%M:%S} UTC - Duration {last-first}")
        else:
            st.caption(f"{scope} - {len(rows)} counted articles - Dates unavailable")
    for n in (3, 7):
        end = event[f"end_{n}"]
        if pd.isna(end):
            st.caption(f"{n}-observation window pending. Later evidence cannot yet be assessed.")
            continue
        col = f"After {n} obs?"
        late = int(narrative[col].eq("Yes").sum())
        asset_late = int(supporting[col].eq("Yes").sum())
        message = (f"{n}-observation window ended {end:%Y-%m-%d %H:%M} UTC. "
                   f"Evidence published later includes {late} narrative articles "
                   f"and {asset_late} of those support {event['asset']}.")
        if late:
            st.warning(message)
        else:
            st.caption(message)
    return supporting


def overview():
    df = choose_news()
    if df is None:
        return
    raw = read_data("news_scored.csv", optional=True)
    narratives = read_data("narratives.csv", optional=True)
    events = checked_events(read_data("event_intelligence_ranking.csv", optional=True))
    cols=st.columns(4)
    cols[0].metric("Scored archive", f"{len(raw):,}" if raw is not None else "N/A")
    cols[1].metric("Assets in view", df["asset"].nunique())
    cols[2].metric("Discovered narratives", f"{len(narratives):,}" if narratives is not None else "N/A")
    cols[3].metric("Event–asset records", f"{len(events):,}" if events is not None else "N/A")
    summary = (
        df.groupby("asset")
        .agg(
            **{
                "Sentiment score": ("sentiment_score", "mean"),
                "Items analysed": ("sentiment_score", "count"),
            }
        )
        .reset_index()
        .rename(columns={"asset": "Ticker"})
        .sort_values("Sentiment score", ascending=False)
    )


    positive = int(
        (df["sentiment_label"] == "positive").sum()
    )

    neutral = int(
        (df["sentiment_label"] == "neutral").sum()
    )

    negative = int(
        (df["sentiment_label"] == "negative").sum()
    )

    overall_score = float(df["sentiment_score"].mean())

    st.subheader("Sentiment overview")
    a,b,c,d=st.columns(4)
    a.metric("Records in view", f"{len(df):,}")
    b.metric("Mean sentiment", f"{overall_score:+.3f}")
    c.metric("Positive", f"{positive:,}")
    d.metric("Negative", f"{negative:,}")
    sentiment_data=pd.DataFrame({"Sentiment":["Positive","Neutral","Negative"],"Articles":[positive,neutral,negative]})
    left_chart, right_chart = st.columns(2)
    with left_chart:
        sentiment_chart(sentiment_data,"Sentiment","Articles","Headline sentiment distribution")
        st.caption("FinBERT classifies headline tone, not expected investment returns.")
    with right_chart:

        fig = px.bar(
            summary,
            x="Ticker",
            y="Sentiment score",
            color="Sentiment score",
            color_continuous_scale="RdYlGn",
            range_color=[-1, 1],
            range_y=[-1, 1],
            hover_data=["Items analysed"],
            title="Average FinBERT headline sentiment",
        )

        fig.update_layout(height=350, margin=dict(l=20,r=20,t=55,b=35))
        fig.add_hline(
            y=0,
            line_dash="dash",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    st.subheader("Asset summary")
    show_table(summary.round({"Sentiment score":4}), "asset_summary")
    if events is not None and {"intelligence_rank","asset","narrative","intelligence_score"}.issubset(events.columns):
        st.subheader("Top-ranked intelligence candidates")
        fields=[c for c in ["intelligence_rank","asset","narrative","intelligence_score","event_credibility_band","ranking_market_status","score_coverage_pct"] if c in events.columns]
        st.dataframe(events.sort_values("intelligence_rank")[fields].head(8),hide_index=True,use_container_width=True)
        st.caption("Rankings and event credibility use retrospective evidence. See Event Intelligence for evidence and market coverage.")


def asset_explorer():
    df = choose_news()
    if df is None:
        return
    st.subheader("Choose your research universe")

    asset_options = (
        ["All assets"]
        + sorted(df["asset"].unique().tolist())
    )

    selected_asset = st.selectbox(
        "Select an asset",
        asset_options,
    )


    if selected_asset == "All assets":

        filtered = df.copy()

    else:

        filtered = df[
            df["asset"] == selected_asset
        ].copy()

        st.markdown(
            f"### {selected_asset} overview"
        )

        avg_score = filtered["sentiment_score"].mean()

        total_articles = len(filtered)

        positive_count = (
            filtered["sentiment_label"] == "positive"
        ).sum()

        negative_count = (
            filtered["sentiment_label"] == "negative"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Average sentiment",
            f"{avg_score:+.3f}",
        )

        col2.metric(
            "Articles analysed",
            total_articles,
        )

        col3.metric(
            "Positive headlines",
            int(positive_count),
        )

        col4.metric(
            "Negative headlines",
            int(negative_count),
        )


    # --------------------------------------------------
    # MARKET PRICE ANALYSIS
    # --------------------------------------------------

    st.subheader("Market Price Analysis")

    PRICE_FILE = DATA_DIR / "market_prices.csv"

    if PRICE_FILE.exists():

        try:
            price_df = pd.read_csv(PRICE_FILE)

            required_price_columns = {"Date", "Close", "asset"}
            if not required_price_columns.issubset(price_df.columns):
                st.error(
                    "The market price file is missing required columns: "
                    "Date, Close, or asset. Run the market price collector again."
                )
            else:
                price_df["Date"] = pd.to_datetime(
                    price_df["Date"],
                    errors="coerce",
                    utc=True,
                )
                price_df["Close"] = pd.to_numeric(
                    price_df["Close"],
                    errors="coerce",
                )
                price_df["asset"] = price_df["asset"].astype(str).str.upper()
                price_df = price_df.dropna(
                    subset=["Date", "Close", "asset"]
                ).copy()

                price_df = completed_prices(price_df, PRICE_FILE)
                price_assets = sorted(set(price_df["asset"].unique()) & set(df["asset"].unique()))
                price_options = [
                    asset for asset in price_assets
                    if selected_asset == "All assets" or asset == selected_asset
                ]

                if price_options:
                    controls_col1, controls_col2 = st.columns([1, 2])

                    with controls_col1:
                        price_asset = st.selectbox(
                            "Select asset for price analysis",
                            price_options,
                        )

                    range_options = {
                        "1 month": 30,
                        "3 months": 90,
                        "6 months": 180,
                        "1 year": 365,
                    }

                    with controls_col2:
                        selected_range = st.selectbox(
                            "Select historical date range",
                            list(range_options.keys()),
                            index=0,
                        )

                    # Anchor the selected window to the latest date in the
                    # downloaded market data, not the computer's current date.
                    all_asset_prices = price_df[
                        price_df["asset"] == price_asset
                    ].sort_values("Date").copy()

                    if all_asset_prices.empty:
                        st.info(f"No market prices are available for {price_asset}.")
                    else:
                        latest_available_date = all_asset_prices["Date"].max()
                        window_days = range_options[selected_range]
                        range_start = latest_available_date - pd.Timedelta(
                            days=window_days
                        )

                        selected_prices = all_asset_prices[
                            all_asset_prices["Date"] >= range_start
                        ].copy()

                        if selected_prices.empty:
                            st.info(
                                f"No {price_asset} prices are available for "
                                f"the selected {selected_range.lower()} range."
                            )
                        else:
                            latest_price = float(selected_prices.iloc[-1]["Close"])
                            first_price = float(selected_prices.iloc[0]["Close"])
                            price_change = (
                                ((latest_price - first_price) / first_price) * 100
                                if first_price else 0.0
                            )

                            price_col1, price_col2, price_col3 = st.columns(3)
                            price_col1.metric(
                                "Latest recorded close",
                                f"{latest_price:,.4f}",
                            )
                            price_col2.metric(
                                f"Price change ({selected_range})",
                                f"{price_change:+.2f}%",
                            )
                            price_col3.metric(
                                "Price records",
                                len(selected_prices),
                            )

                            fig_price = px.line(
                                selected_prices,
                                x="Date",
                                y="Close",
                                title=(
                                    f"{price_asset} Closing Price — "
                                    f"{selected_range}"
                                ),
                                markers=True,
                            )
                            fig_price.update_layout(
                                xaxis_title="Date",
                                yaxis_title="Closing price",
                            )
                            st.plotly_chart(
                                fig_price,
                                use_container_width=True,
                            )

                            st.caption(
                                "Available market price history: "
                                f"{all_asset_prices['Date'].min().date()} to "
                                f"{latest_available_date.date()}."
                            )

                            # --------------------------------------------------
                            # PRICE VS SENTIMENT COMPARISON
                            # --------------------------------------------------

                            st.subheader("Price vs Sentiment Analysis")

                            comparison_prices = selected_prices.copy()
                            comparison_prices["date"] = (
                                comparison_prices["Date"].dt.date
                            )
                            comparison_prices["daily_return_pct"] = (
                                comparison_prices["Close"].pct_change() * 100
                            )

                            daily_returns = (
                                comparison_prices.groupby("date", as_index=False)
                                ["daily_return_pct"].mean()
                            )

                            comparison_news = df[
                                df["asset"].astype(str).str.upper() == price_asset
                            ].copy()
                            comparison_news["published_dt"] = pd.to_datetime(
                                comparison_news["published_at"],
                                errors="coerce",
                                utc=True,
                            )
                            comparison_news["sentiment_score"] = pd.to_numeric(
                                comparison_news["sentiment_score"],
                                errors="coerce",
                            )
                            comparison_news = comparison_news.dropna(
                                subset=["published_dt", "sentiment_score"]
                            )
                            comparison_news["date"] = (
                                comparison_news["published_dt"].dt.date
                            )
                            comparison_news = comparison_news[
                                comparison_news["published_dt"] >= range_start
                            ]

                            daily_sentiment = (
                                comparison_news.groupby("date", as_index=False)
                                .agg(
                                    average_sentiment=("sentiment_score", "mean"),
                                    articles_analysed=("sentiment_score", "count"),
                                )
                            )

                            comparison_df = pd.merge(
                                daily_sentiment,
                                daily_returns,
                                on="date",
                                how="inner",
                            ).dropna(
                                subset=["average_sentiment", "daily_return_pct"]
                            ).sort_values("date")

                            if len(comparison_df) >= 3:
                                correlation = comparison_df[
                                    "average_sentiment"
                                ].corr(comparison_df["daily_return_pct"])

                                metric_col1, metric_col2, metric_col3 = st.columns(3)
                                metric_col1.metric(
                                    "Sentiment / return correlation",
                                    f"{correlation:+.3f}"
                                    if pd.notna(correlation) else "N/A",
                                )
                                metric_col2.metric(
                                    "Matched trading days",
                                    len(comparison_df),
                                )
                                metric_col3.metric(
                                    "Average daily price change",
                                    f'{comparison_df["daily_return_pct"].mean():+.2f}%',
                                )

                                comparison_fig = make_subplots(
                                    specs=[[{"secondary_y": True}]]
                                )
                                comparison_fig.add_trace(
                                    go.Bar(
                                        x=comparison_df["date"],
                                        y=comparison_df["daily_return_pct"],
                                        name="Daily price change (%)",
                                        opacity=0.55,
                                    ),
                                    secondary_y=False,
                                )
                                comparison_fig.add_trace(
                                    go.Scatter(
                                        x=comparison_df["date"],
                                        y=comparison_df["average_sentiment"],
                                        name="Average FinBERT sentiment",
                                        mode="lines+markers",
                                    ),
                                    secondary_y=True,
                                )
                                comparison_fig.update_layout(
                                    title=(
                                        f"{price_asset}: Price Returns vs News Sentiment "
                                        f"({selected_range})"
                                    ),
                                    xaxis_title="Date",
                                    legend_title="Metric",
                                    hovermode="x unified",
                                )
                                comparison_fig.update_yaxes(
                                    title_text="Daily price change (%)",
                                    secondary_y=False,
                                )
                                comparison_fig.update_yaxes(
                                    title_text="Average sentiment (-1 to +1)",
                                    range=[-1, 1],
                                    secondary_y=True,
                                )
                                st.plotly_chart(
                                    comparison_fig,
                                    use_container_width=True,
                                )
                                st.caption(
                                    "Correlation measures whether daily sentiment and "
                                    "daily price returns moved together on matched dates. "
                                    "It does not prove causation or predict future prices."
                                )
                            else:
                                st.info(
                                    f"Only {len(comparison_df)} matched dates are currently "
                                    f"available for {price_asset} in the selected "
                                    f"{selected_range} range. At least 3 matched dates "
                                    "are needed to calculate a correlation. Your price "
                                    "history can be longer than the saved news history."
                                )

                            if not comparison_news.empty:
                                news_first = comparison_news["published_dt"].min().date()
                                news_last = comparison_news["published_dt"].max().date()
                                st.caption(
                                    "Saved news sentiment for this asset currently covers "
                                    f"{news_first} to {news_last} "
                                    f"({len(comparison_news)} headlines in this selected window). "
                                    "The date-range selector filters existing data; it does "
                                    "not create older news records."
                                )
                            else:
                                st.warning(
                                    "No saved news sentiment is available for this asset "
                                    "inside the selected date range."
                                )
                else:
                    st.info("No price data available for the selected asset.")

        except (OSError, pd.errors.ParserError, KeyError, ValueError) as exc:
            st.error(f"Could not display market prices: {exc}")

    else:
        st.warning(
            "Market price data not found. Run the market price collector first."
        )

    st.subheader(
        f"Sentiment breakdown — {selected_asset}"
    )

    asset_sentiment = (
        filtered["sentiment_label"]
        .value_counts()
        .reindex(
            ["positive", "neutral", "negative"],
            fill_value=0,
        )
        .rename_axis("Sentiment")
        .reset_index(name="Headline count")
    )


    sentiment_chart(asset_sentiment, "Sentiment", "Headline count", "Headline sentiment distribution")

    # --------------------------------------------------
    # 12. STRONGEST POSITIVE AND NEGATIVE HEADLINES
    # --------------------------------------------------

    st.subheader(
        "Strongest positive and negative headlines"
    )


    positive_news = (
        filtered[
            filtered["sentiment_label"] == "positive"
        ]
        .sort_values(
            "sentiment_score",
            ascending=False,
        )
    )

    negative_news = (
        filtered[
            filtered["sentiment_label"] == "negative"
        ]
        .sort_values(
            "sentiment_score",
            ascending=True,
        )
    )


    left, right = st.columns(2)


    with left:

        st.markdown("### 🟢 Most positive headline")

        if not positive_news.empty:

            article = positive_news.iloc[0]

            st.write(article["title"])

            st.metric(
                "Positive sentiment score",
                f'{article["sentiment_score"]:+.3f}',
            )

            source = article.get(
                "source_name",
                "Unknown source",
            )

            st.caption(
                source if pd.notna(source) else "Unknown source"
            )

            if pd.notna(article["url"]):
                st.link_button(
                    "Read article",
                    article["url"],
                )

        else:

            st.info("No positive headlines found.")


    with right:

        st.markdown("### 🔴 Most negative headline")

        if not negative_news.empty:

            article = negative_news.iloc[0]

            st.write(article["title"])

            st.metric(
                "Negative sentiment score",
                f'{article["sentiment_score"]:+.3f}',
            )

            source = article.get(
                "source_name",
                "Unknown source",
            )

            st.caption(
                source if pd.notna(source) else "Unknown source"
            )

            if pd.notna(article["url"]):
                st.link_button(
                    "Read article",
                    article["url"],
                )

        else:

            st.info("No negative headlines found.")


    # --------------------------------------------------
    # 13. SENTIMENT TREND OVER TIME
    # --------------------------------------------------

    st.subheader(
        f"Sentiment trend — {selected_asset}"
    )

    trend_df = filtered.copy()

    trend_df["published_dt"] = pd.to_datetime(
        trend_df["published_at"],
        errors="coerce",
        utc=True,
    )

    trend_df = trend_df.dropna(
        subset=["published_dt"]
    )


    if not trend_df.empty:

        # Group articles by publication date.
        trend_df["date"] = (
            trend_df["published_dt"].dt.date
        )

        daily_trend = (
            trend_df.groupby("date", as_index=False)
            .agg(
                average_sentiment=(
                    "sentiment_score",
                    "mean",
                ),
                articles_analysed=(
                    "sentiment_score",
                    "count",
                ),
            )
            .sort_values("date")
        )


        fig_trend = px.line(
            daily_trend,
            x="date",
            y="average_sentiment",
            markers=True,
            hover_data=["articles_analysed"],
            title="Daily average FinBERT sentiment",
        )


        fig_trend.add_hline(
            y=0,
            line_dash="dash",
            line_color="gray",
        )


        fig_trend.update_yaxes(
            title="Average sentiment",
            range=[-1, 1],
        )

        fig_trend.update_xaxes(
            title="Date",
        )


        st.plotly_chart(
            fig_trend,
            use_container_width=True,
        )

    else:

        st.info(
            "No valid publication dates available for this asset."
        )


    # --------------------------------------------------
    # 14. FILTER NEWS BY SENTIMENT
    # --------------------------------------------------

    filter_label = st.selectbox(
        "Filter by sentiment",
        ["All", "positive", "neutral", "negative"],
    )


    if filter_label != "All":

        filtered = filtered[
            filtered["sentiment_label"] == filter_label
        ].copy()


    # --------------------------------------------------
    # 15. SORT NEWS BY PUBLICATION DATE
    # --------------------------------------------------

    filtered["published_at"] = (
        filtered["published_at"].fillna("")
    )

    filtered["_published_sort"] = pd.to_datetime(
        filtered["published_at"],
        errors="coerce",
        utc=True,
    )

    filtered = filtered.sort_values(
        "_published_sort",
        ascending=False,
        na_position="last",
    )


    # --------------------------------------------------
    # 16. DISPLAY RECENT NEWS TABLE
    # --------------------------------------------------

    display = filtered[
        [
            "asset",
            "published_at",
            "title",
            "sentiment_label",
            "sentiment_score",
            "url",
        ]
    ].rename(
        columns={
            "asset": "Ticker",
            "published_at": "Published",
            "title": "Headline",
            "sentiment_label": "Sentiment",
            "sentiment_score": "Score",
            "url": "Article URL",
        }
    )


    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Article URL": st.column_config.LinkColumn(
                "Article",
                display_text="Open article",
            ),
            "Score": st.column_config.NumberColumn(
                format="%.3f",
            ),
        },
    )


def narrative_radar():
    df = choose_news()
    if df is None:
        return
    selected_asset = st.selectbox("Radar asset", ["All assets"] + sorted(df["asset"].unique().tolist()), key="radar_asset")
    st.divider()
    st.subheader("Cross-asset monitoring")
    st.caption(
        "Detects unusual news sentiment, attention spikes and price divergence "
        "across tracked assets. This is an observation tool, not a trading signal."
    )

    if PRICE_FILE.exists():
        try:
            radar_prices = pd.read_csv(PRICE_FILE)

            radar_required_price_columns = {"Date", "Close", "asset"}
            if not radar_required_price_columns.issubset(radar_prices.columns):
                st.warning(
                    "The narrative radar needs Date, Close and asset columns "
                    "in market_prices.csv."
                )
            else:
                radar_prices["Date"] = pd.to_datetime(
                    radar_prices["Date"],
                    errors="coerce",
                    utc=True,
                )
                radar_prices["Close"] = pd.to_numeric(
                    radar_prices["Close"],
                    errors="coerce",
                )
                radar_prices["asset"] = (
                    radar_prices["asset"].astype(str).str.upper()
                )
                radar_prices = radar_prices.dropna(
                    subset=["Date", "Close", "asset"]
                ).copy()

                radar_prices = completed_prices(radar_prices, PRICE_FILE)
                radar_news = df.copy()
                radar_news["asset"] = (
                    radar_news["asset"].astype(str).str.upper()
                )
                radar_news["published_dt"] = pd.to_datetime(
                    radar_news["published_at"],
                    errors="coerce",
                    utc=True,
                )
                radar_news["sentiment_score"] = pd.to_numeric(
                    radar_news["sentiment_score"],
                    errors="coerce",
                )
                radar_news = radar_news.dropna(
                    subset=["published_dt", "sentiment_score"]
                ).copy()

                if selected_asset != "All assets":
                    radar_news = radar_news[
                        radar_news["asset"] == selected_asset
                    ].copy()
                    radar_prices = radar_prices[
                        radar_prices["asset"] == selected_asset
                    ].copy()

                radar_news["date"] = radar_news["published_dt"].dt.floor("D")

                daily_radar_news = (
                    radar_news.groupby(["asset", "date"], as_index=False)
                    .agg(
                        average_sentiment=("sentiment_score", "mean"),
                        article_count=("sentiment_score", "count"),
                    )
                )

                radar_prices = radar_prices.sort_values(["asset", "Date"])
                radar_prices["date"] = radar_prices["Date"].dt.floor("D")
                radar_prices["daily_return_pct"] = (
                    radar_prices.groupby("asset")["Close"].pct_change() * 100
                )

                daily_radar_prices = (
                    radar_prices.groupby(["asset", "date"], as_index=False)
                    .agg(daily_return_pct=("daily_return_pct", "mean"))
                )

                radar_matched = pd.merge(
                    daily_radar_news,
                    daily_radar_prices,
                    on=["asset", "date"],
                    how="inner",
                ).dropna(
                    subset=["average_sentiment", "daily_return_pct"]
                )

                radar_rows = []

                for ticker, asset_history in radar_matched.groupby("asset"):
                    asset_history = asset_history.sort_values("date").reset_index(
                        drop=True
                    )

                    if asset_history.empty:
                        continue

                    latest = asset_history.iloc[-1]
                    previous = asset_history.iloc[:-1].tail(7)

                    sentiment_z = float("nan")
                    attention_multiple = float("nan")
                    baseline_ready = len(previous) >= 3

                    if baseline_ready:
                        sentiment_std = previous["average_sentiment"].std(ddof=0)
                        sentiment_mean = previous["average_sentiment"].mean()

                        if pd.notna(sentiment_std) and sentiment_std > 0:
                            sentiment_z = (
                                latest["average_sentiment"] - sentiment_mean
                            ) / sentiment_std

                        attention_mean = previous["article_count"].mean()
                        if pd.notna(attention_mean) and attention_mean > 0:
                            attention_multiple = (
                                latest["article_count"] / attention_mean
                            )

                    sentiment_value = float(latest["average_sentiment"])
                    return_value = float(latest["daily_return_pct"])

                    divergence = (
                        (sentiment_value >= 0.10 and return_value <= -0.50)
                        or (sentiment_value <= -0.10 and return_value >= 0.50)
                    )

                    attention_spike = (
                        pd.notna(attention_multiple)
                        and attention_multiple >= 1.5
                    )
                    positive_shock = (
                        pd.notna(sentiment_z) and sentiment_z >= 1.5
                    )
                    negative_shock = (
                        pd.notna(sentiment_z) and sentiment_z <= -1.5
                    )

                    if not baseline_ready:
                        signal = (
                            "Early divergence — baseline building"
                            if divergence
                            else "Building baseline"
                        )
                    elif divergence and (attention_spike or abs(sentiment_z) >= 1.5 if pd.notna(sentiment_z) else attention_spike):
                        signal = "High-attention price divergence"
                    elif positive_shock and attention_spike:
                        signal = "Positive sentiment shock"
                    elif negative_shock and attention_spike:
                        signal = "Negative sentiment shock"
                    elif attention_spike:
                        signal = "News attention spike"
                    elif positive_shock:
                        signal = "Positive sentiment shift"
                    elif negative_shock:
                        signal = "Negative sentiment shift"
                    elif divergence:
                        signal = "Price–sentiment divergence"
                    elif sentiment_value >= 0.10 and return_value > 0:
                        signal = "Positive narrative alignment"
                    elif sentiment_value <= -0.10 and return_value < 0:
                        signal = "Negative narrative alignment"
                    else:
                        signal = "Mixed / neutral"

                    radar_rows.append(
                        {
                            "Asset": ticker,
                            "Latest matched date": latest["date"].date(),
                            "Radar signal": signal,
                            "Daily articles": int(latest["article_count"]),
                            "Observation caveat": "Small sample (<5)" if latest["article_count"] < 5 else "No automatic caveat",
                            "Average sentiment": sentiment_value,
                            "Daily price return (%)": return_value,
                            "Sentiment shock (z)": sentiment_z,
                            "News volume vs baseline (x)": attention_multiple,
                            "_divergence": divergence,
                            "_attention_spike": attention_spike,
                            "_shock": positive_shock or negative_shock,
                        }
                    )

                radar_result = pd.DataFrame(radar_rows)

                if radar_result.empty:
                    st.info(
                        "No dates currently match between saved news and daily market "
                        "prices. The radar will populate as matching dates are available."
                    )
                else:
                    flagged = radar_result["Observation caveat"].ne("No automatic caveat").sum()
                    if flagged:
                        st.warning(f"{flagged} asset observation(s) have small headline samples. A sample below five is a display caution, not a validated statistical threshold.")
                    divergence_count = int(radar_result["_divergence"].sum())
                    anomaly_count = int(
                        (
                            radar_result["_attention_spike"]
                            | radar_result["_shock"]
                        ).sum()
                    )

                    radar_col1, radar_col2, radar_col3 = st.columns(3)
                    radar_col1.metric(
                        "Assets with matched data",
                        len(radar_result),
                    )
                    radar_col2.metric(
                        "Unusual attention / sentiment",
                        anomaly_count,
                    )
                    radar_col3.metric(
                        "News–price divergences",
                        divergence_count,
                    )

                    display_radar = radar_result[
                        [
                            "Asset",
                            "Latest matched date",
                            "Radar signal",
                            "Daily articles",
                            "Observation caveat",
                            "Average sentiment",
                            "Daily price return (%)",
                            "Sentiment shock (z)",
                            "News volume vs baseline (x)",
                        ]
                    ].copy()

                    st.dataframe(
                        display_radar.sort_values(
                            ["Radar signal", "Asset"]
                        ),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Average sentiment": st.column_config.NumberColumn(
                                format="%.3f"
                            ),
                            "Daily price return (%)": st.column_config.NumberColumn(
                                format="%+.2f%%"
                            ),
                            "Sentiment shock (z)": st.column_config.NumberColumn(
                                format="%+.2f"
                            ),
                            "News volume vs baseline (x)": st.column_config.NumberColumn(
                                format="%.2fx"
                            ),
                        },
                    )

                    radar_chart = px.scatter(
                        radar_result,
                        x="Average sentiment",
                        y="Daily price return (%)",
                        size="Daily articles",
                        color="Radar signal",
                        hover_name="Asset",
                        hover_data=[
                            "Latest matched date",
                            "Observation caveat",
                            "Sentiment shock (z)",
                            "News volume vs baseline (x)",
                        ],
                        title="Cross-asset narrative map",
                        size_max=32,
                    )
                    radar_chart.add_hline(y=0, line_dash="dash", line_color="gray")
                    radar_chart.add_vline(x=0, line_dash="dash", line_color="gray")
                    radar_chart.update_layout(
                        xaxis_title="Average news sentiment (-1 to +1)",
                        yaxis_title="Daily price return (%)",
                        legend_title="Radar signal",
                    )
                    st.plotly_chart(
                        radar_chart,
                        use_container_width=True,
                    )

                    with st.expander("How the Narrative Radar works"):
                        st.markdown(
                            """
                            - **Sentiment shock:** today's average FinBERT score is
                              compared with the previous seven matched news/price days.
                            - **Attention spike:** today's headline count is compared
                              with the average count across those previous days.
                            - **Price divergence:** positive sentiment with a materially
                              falling price, or negative sentiment with a materially
                              rising price.
                            - **Baseline:** at least three earlier matched observations
                              are required before unusual sentiment or attention is
                              classified.
                            """
                        )
                        st.caption(
                            "The radar compares news and price movement on the same UTC "
                            "calendar date. It is descriptive, may be affected by small "
                            "samples and publication timing, and does not establish "
                            "causation or predict future returns."
                        )

        except (OSError, pd.errors.ParserError, KeyError, ValueError) as exc:
            st.error(f"Could not build the Market Narrative Radar: {exc}")
    else:
        st.info(
            "Market price data is needed for the Narrative Radar. "
            "Run the market price collector first."
        )

    st.subheader("Discovered narrative clusters")
    st.caption("These clusters come from the production quality-filtered corpus, regardless of the radar news-universe selection.")
    clusters=read_data("narratives.csv")
    if clusters is not None:
        show_table(clusters, "narratives")
        evidence=read_data("validated_narratives_v4.csv",optional=True)
        if evidence is not None:
            st.subheader("Narrative validation (retrospective)")
            show_table(evidence,"validated_narratives")


def event_intelligence():
    st.divider()
    st.subheader("Ranked financial event candidates")

    st.caption(
        "Ranks validated financial events using retrospective event credibility, "
        "publisher evidence, observed market reaction and sentiment alignment. "
        "Scores describe available evidence, not future price predictions."
    )

    if not RANKING_FILE.exists():

        st.info(
            "Event rankings are not available. Run event_impact_engine.py "
            "and event_intelligence_ranking.py first."
        )

    else:

        try:
            event_df = checked_events(pd.read_csv(RANKING_FILE))

            if event_df.empty:
                st.info("No event intelligence records are available.")

            else:

                # --------------------------------------------------
                # PREPARE EVENT DATA
                # --------------------------------------------------

                numeric_columns = [
                    "narrative_id",
                    "intelligence_rank",
                    "intelligence_score",
                    "event_score",
                    "ranking_credibility_score",
                    "ranking_source_strength_score",
                    "ranking_market_reaction_score",
                    "ranking_sentiment_alignment_score",
                    "ranking_market_return_pct",
                    "event_day_return_pct",
                    "post_event_return_1obs_pct",
                    "post_event_return_3obs_pct",
                    "post_event_return_7obs_pct",
                    "excess_return_3obs_pct",
                    "return_3d",
                    "average_event_sentiment",
                    "editorial_publisher_count",
                    "wire_service_count",
                    "corporate_source_count",
                    "article_count",
                    "post_event_observations",
                    "observations_available_3d",
                    "score_coverage_pct",
                    "market_component_coverage_pct",
                ]

                for column in numeric_columns:
                    if column in event_df.columns:
                        event_df[column] = pd.to_numeric(
                            event_df[column],
                            errors="coerce",
                        )

                required_event_columns = [
                    "asset",
                    "narrative",
                    "intelligence_rank",
                    "intelligence_score",
                    "intelligence_tier",
                    "event_score",
                    "event_credibility_band",
                    "ranking_market_status",
                ]

                missing_columns = [
                    column for column in required_event_columns
                    if column not in event_df.columns
                ]

                if missing_columns:
                    st.error(
                        "The ranking file is missing required columns: "
                        + ", ".join(missing_columns)
                    )
                    return

                event_df["asset"] = (
                    event_df["asset"]
                    .fillna("Unknown")
                    .astype(str)
                    .str.upper()
                )

                event_df["narrative"] = (
                    event_df["narrative"]
                    .fillna("Unnamed event")
                    .astype(str)
                )

                event_df = event_df.dropna(
                    subset=["intelligence_score"]
                ).copy()

                event_df = event_df.sort_values(
                    ["intelligence_rank", "intelligence_score"],
                    ascending=[True, False],
                    na_position="last",
                )

                # --------------------------------------------------
                # FILTERS
                # --------------------------------------------------

                st.markdown("### Filter events")

                filter_col1, filter_col2, filter_col3 = st.columns(3)

                with filter_col1:
                    asset_options = (
                        ["All assets"]
                        + sorted(event_df["asset"].unique().tolist())
                    )

                    event_asset_filter = st.selectbox(
                        "Asset",
                        asset_options,
                        key="event_asset_filter",
                    )

                with filter_col2:
                    tier_options = sorted(
                        event_df["intelligence_tier"]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    tier_filter = st.selectbox(
                        "Intelligence tier",
                        ["All tiers"] + tier_options,
                        key="event_tier_filter",
                    )

                with filter_col3:
                    credibility_options = sorted(
                        event_df["event_credibility_band"]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    credibility_filter = st.selectbox(
                        "Event credibility",
                        ["All levels"] + credibility_options,
                        key="event_credibility_filter",
                    )

                st.button("Reset filters", on_click=reset_event_filters)
                visible_events = event_df.copy()

                if event_asset_filter != "All assets":
                    visible_events = visible_events[
                        visible_events["asset"] == event_asset_filter
                    ]

                if tier_filter != "All tiers":
                    visible_events = visible_events[
                        visible_events["intelligence_tier"].astype(str)
                        == tier_filter
                    ]

                if credibility_filter != "All levels":
                    visible_events = visible_events[
                        visible_events["event_credibility_band"].astype(str)
                        == credibility_filter
                    ]

                # --------------------------------------------------
                # SUMMARY METRICS
                # --------------------------------------------------

                st.markdown("### Intelligence overview")

                metric1, metric2, metric3, metric4 = st.columns(4)

                metric1.metric(
                    "Events in view",
                    len(visible_events),
                )

                high_tier_count = int(
                    visible_events["intelligence_tier"]
                    .astype(str)
                    .str.contains("Tier 1|Tier 2", case=False, na=False)
                    .sum()
                )

                metric2.metric(
                    "High intelligence events",
                    high_tier_count,
                )

                average_score = visible_events[
                    "intelligence_score"
                ].mean()

                metric3.metric(
                    "Average intelligence score",
                    f"{average_score:.1f}/100"
                    if pd.notna(average_score)
                    else "N/A",
                )

                complete_count = int(
                    visible_events.apply(
                        has_three_observations,
                        axis=1,
                    ).sum()
                )

                metric4.metric(
                    "Sufficient market windows (3+ obs)",
                    f"{complete_count}/{len(visible_events)}",
                )

                if visible_events.empty:

                    st.info("No events match the selected filters.")

                else:

                    # --------------------------------------------------
                    # IMPORTANT DATA COMPLETENESS WARNING
                    # --------------------------------------------------

                    insufficient_events = visible_events[
                        ~visible_events.apply(
                            has_three_observations,
                            axis=1,
                        )
                    ]

                    if not insufficient_events.empty:
                        st.warning(
                            f"{len(insufficient_events)} event(s) currently have "
                            "insufficient post-event market observations. Their "
                            "intelligence scores must not be interpreted as "
                            "confirmed market performance."
                        )

                    # --------------------------------------------------
                    # RANKED EVENT TABLE
                    # --------------------------------------------------

                    st.markdown("### Ranked events")

                    table_mapping = {
                        "intelligence_rank": "Rank",
                        "asset": "Asset",
                        "narrative": "Event",
                        "intelligence_score": "Intelligence score",
                        "intelligence_tier": "Intelligence tier",
                        "event_score": "Credibility score",
                        "event_credibility_band": "Credibility",
                        "editorial_publisher_count": "Editorial publishers",
                        "wire_service_count": "Wire services",
                        "event_day_return_pct": "Raw event-day return (%)",
                        "post_event_return_3obs_pct": "Raw return 3 obs (%)",
                        "ranking_market_reaction_score": "Market reaction score",
                        "ranking_sentiment_alignment_score": "Sentiment alignment",
                        "ranking_market_status": "Market status",
                        "score_coverage_pct": "Score coverage (%)",
                    }

                    available_columns = [
                        column for column in table_mapping
                        if column in visible_events.columns
                    ]

                    display_events = visible_events[
                        available_columns
                    ].copy().rename(columns=table_mapping)

                    st.dataframe(
                        display_events,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Intelligence score": st.column_config.NumberColumn(
                                format="%.1f",
                            ),
                            "Credibility score": st.column_config.NumberColumn(
                                format="%.1f",
                            ),
                            "Market reaction score": st.column_config.NumberColumn(
                                format="%.1f",
                            ),
                            "Sentiment alignment": st.column_config.NumberColumn(
                                format="%.1f",
                            ),
                            "Raw event-day return (%)": st.column_config.NumberColumn(
                                format="%+.2f%%",
                            ),
                            "Raw return 3 obs (%)": st.column_config.NumberColumn(
                                format="%+.2f%%",
                            ),
                        },
                    )

                    # --------------------------------------------------
                    # INTELLIGENCE SCORE CHART
                    # --------------------------------------------------

                    st.markdown("### Highest-ranked events")

                    chart_data = visible_events.head(15).copy()

                    chart_data["event_label"] = (
                        chart_data["asset"]
                        + " — "
                        + chart_data["narrative"].map(clean_narrative_label).str.slice(0, 65)
                    )

                    chart_data["market evidence"] = chart_data.apply(
                        lambda row: (
                            "Sufficient"
                            if has_three_observations(row)
                            else "Incomplete"
                        ),
                        axis=1,
                    )

                    score_chart = px.bar(
                        chart_data,
                        x="intelligence_score",
                        y="event_label",
                        orientation="h",
                        color="market evidence",
                        color_discrete_map={
                            "Sufficient": "#16A34A",
                            "Incomplete": "#F59E0B",
                        },
                        range_x=[0, 100],
                        title="Event intelligence ranking — top 15",
                        hover_data=[
                            column for column in [
                                "intelligence_rank",
                                "event_score",
                                "intelligence_tier",
                                "ranking_market_status",
                                "ranking_market_reaction_score",
                                "ranking_market_return_pct",
                            ]
                            if column in chart_data.columns
                        ],
                    )

                    score_chart.update_layout(
                        xaxis_title="Intelligence score (0–100)",
                        yaxis_title="",
                        legend_title="Market evidence",
                    )
                    score_chart.update_yaxes(
                        categoryorder="array",
                        categoryarray=chart_data["event_label"].tolist(),
                        autorange="reversed",
                    )

                    st.plotly_chart(
                        score_chart,
                        use_container_width=True,
                    )

                    # --------------------------------------------------
                    # EVENT DETAIL SELECTOR
                    # --------------------------------------------------

                    st.markdown("### Investigate an event")

                    event_indices = visible_events.index.tolist()

                    selected_event_index = st.selectbox(
                        "Select an event",
                        event_indices,
                        format_func=lambda idx: (
                            f"{visible_events.loc[idx, 'intelligence_rank']}. "
                            f"{visible_events.loc[idx, 'asset']} — "
                            f"{visible_events.loc[idx, 'narrative'][:85]} "
                            f"({visible_events.loc[idx, 'intelligence_score']:.1f}/100)"
                        ),
                        key="selected_intelligence_event",
                    )

                    selected_event = visible_events.loc[
                        selected_event_index
                    ]

                    # --------------------------------------------------
                    # EVENT CREDIBILITY AND SOURCE EVIDENCE
                    # --------------------------------------------------

                    st.divider()
                    st.markdown("### Retrospective event credibility and source evidence")

                    detail_col1, detail_col2, detail_col3, detail_col4 = st.columns(4)

                    detail_col1.metric(
                        "Intelligence score",
                        format_number(
                            safe_number(selected_event, "intelligence_score"),
                            "/100",
                            1,
                        ),
                    )

                    detail_col2.metric(
                        "Event credibility",
                        format_number(
                            safe_number(selected_event, "event_score"),
                            "/100",
                            1,
                        ),
                    )

                    detail_col3.metric(
                        "Editorial publishers",
                        format_number(
                            safe_number(selected_event, "editorial_publisher_count"),
                            "",
                            0,
                        ),
                    )

                    detail_col4.metric(
                        "Wire service sources",
                        format_number(
                            safe_number(selected_event, "wire_service_count"),
                            "",
                            0,
                        ),
                    )

                    st.write(
                        f"**Asset:** {selected_event['asset']}  \n"
                        f"**Narrative:** {selected_event['narrative']}  \n"
                        f"**Credibility classification:** "
                        f"{selected_event.get('event_classification', 'N/A')}  \n"
                        f"**Credibility band:** "
                        f"{selected_event.get('event_credibility_band', 'N/A')}  \n"
                        f"**Validation reasons:** "
                        f"{selected_event.get('validation_reasons', 'N/A')}"
                    )

                    source_col1, source_col2, source_col3 = st.columns(3)

                    source_col1.metric(
                        "Corporate sources",
                        format_number(
                            safe_number(selected_event, "corporate_source_count"),
                            "",
                            0,
                        ),
                    )

                    source_col2.metric(
                        "Narrative articles",
                        format_number(
                            safe_number(selected_event, "article_count"),
                            "",
                            0,
                        ),
                    )

                    source_col3.metric(
                        "Full narrative sentiment (retrospective)",
                        format_number(
                            safe_number(selected_event, "average_event_sentiment"),
                            "",
                            3,
                        ),
                    )

                    # --------------------------------------------------
                    # MARKET REACTION
                    # --------------------------------------------------

                    st.divider()
                    st.markdown("### Observed market reaction - raw returns")

                    market_status = str(
                        selected_event.get(
                            "ranking_market_status",
                            "Unknown",
                        )
                    )

                    has_reaction_window = has_three_observations(
                        selected_event
                    )

                    if has_reaction_window:
                        st.success(
                            f"Market observation status: {market_status}"
                        )
                    else:
                        st.warning(
                            f"Market observation status: {market_status}. "
                            "The required three post-event observations are not available."
                        )

                    reaction_col1, reaction_col2, reaction_col3, reaction_col4 = (
                        st.columns(4)
                    )

                    reaction_col1.metric(
                        "Event-day return",
                        format_number(
                            safe_number(
                                selected_event,
                                "event_day_return_pct",
                            ),
                            "%",
                        ),
                    )

                    reaction_col2.metric(
                        "Post-event return (1 obs)",
                        format_number(
                            safe_number(
                                selected_event,
                                "post_event_return_1obs_pct",
                            ),
                            "%",
                        ),
                    )

                    reaction_col3.metric(
                        "Post-event return (3 obs)",
                        format_number(
                            safe_number(
                                selected_event,
                                "post_event_return_3obs_pct",
                            ),
                            "%",
                        ),
                    )

                    reaction_col4.metric(
                        "Post-event return (7 obs)",
                        format_number(
                            safe_number(
                                selected_event,
                                "post_event_return_7obs_pct",
                            ),
                            "%",
                        ),
                    )

                    score_col1, score_col2, score_col3 = st.columns(3)

                    score_col1.metric(
                        "Market reaction score",
                        format_number(
                            safe_number(
                                selected_event,
                                "ranking_market_reaction_score",
                            ),
                            "/100",
                            1,
                        ),
                    )

                    score_col2.metric(
                        "Sentiment alignment score",
                        format_number(
                            safe_number(
                                selected_event,
                                "ranking_sentiment_alignment_score",
                            ),
                            "/100",
                            1,
                        ),
                    )

                    score_col3.metric(
                        "Market component coverage",
                        format_number(
                            safe_number(
                                selected_event,
                                "market_component_coverage_pct",
                            ),
                            "%",
                            0,
                        ),
                    )

                    st.metric("Ranking score coverage", format_number(safe_number(selected_event, "score_coverage_pct"), "%", 0))
                    st.caption("Score coverage measures available scoring components, not the completeness of the seven-observation market window. Partial observations are shown as partial.")
                    st.write("Market event date:", str(selected_event.get("market_event_date", "N/A")))
                    st.write("Three-observation benchmark excess return:", format_number(safe_number(selected_event, "excess_return_3obs_pct"), "%"))
                    st.write("Three-observation volatility-adjusted return:", format_number(safe_number(selected_event, "volatility_adjusted_return_3obs")))
                    # Explain the return measure correctly.
                    st.caption(
                        "Raw returns measure the asset alone. Stock return magnitude uses the raw three-observation "
                        "return minus the S&P 500 return on matching dates. Crypto uses the raw return. "
                        "Alignment compares retrospective asset-specific sentiment with the raw three-observation "
                        "return, even when the excess return has the opposite sign."
                    )
                    st.write("Retrospective asset sentiment", format_number(safe_number(selected_event, "average_sentiment"), "", 3))

                    if not has_reaction_window:
                        st.warning(
                            "Do not interpret a missing market reaction score as zero. "
                            "It means the required post-event observations are not "
                            "available yet."
                        )

                    # --------------------------------------------------
                    # RANKING EXPLANATION
                    # --------------------------------------------------

                    explanation = selected_event.get(
                        "ranking_explanation",
                        pd.NA,
                    )

                    if pd.notna(explanation):
                        st.info(str(explanation))

                    # --------------------------------------------------
                    # SUPPORTING HEADLINES
                    # --------------------------------------------------

                    st.divider()
                    st.markdown("### Supporting headlines and evidence dates")

                    if VALIDATED_ARTICLES_FILE.exists():

                        articles_df = pd.read_csv(
                            VALIDATED_ARTICLES_FILE
                        )

                        if articles_df.empty:
                            st.info("No validated article records are available.")

                        else:
                            supporting = evidence_details(articles_df, selected_event)

                            if supporting.empty:

                                st.info(
                                    "No supporting articles matched this event "
                                    "and asset in validated_articles_v4.csv."
                                )

                            else:

                                st.caption(
                                    "Showing up to 20 of the latest asset-specific headlines."
                                )

                                supporting = supporting.head(20).copy()

                                display_mapping = {
                                    "published_at": "Published",
                                    "After 3 obs?": "After 3 obs?",
                                    "After 7 obs?": "After 7 obs?",
                                    "source_name": "Original source",
                                    "normalised_publisher": "Publisher",
                                    "publisher_type": "Publisher type",
                                    "title": "Headline",
                                    "sentiment_score": "Sentiment",
                                    "attributed_origin": "Attributed origin",
                                    "duplicate_type": "Duplicate classification",
                                    "url": "Article URL",
                                }

                                article_columns = [
                                    column for column in display_mapping
                                    if column in supporting.columns
                                ]

                                article_display = supporting[
                                    article_columns
                                ].rename(columns=display_mapping)

                                st.dataframe(
                                    article_display,
                                    use_container_width=True,
                                    hide_index=True,
                                    column_config={
                                        "Article URL": st.column_config.LinkColumn(
                                            "Article",
                                            display_text="Open article",
                                        ),
                                        "Sentiment": st.column_config.NumberColumn(
                                            format="%+.3f",
                                        ),
                                    },
                                )

                    else:

                        st.info(
                            "Supporting headlines require "
                            "data/validated_articles_v4.csv."
                        )

                    # --------------------------------------------------
                    # SCORING METHODOLOGY
                    # --------------------------------------------------

                    with st.expander(
                        "How the Event Intelligence ranking works"
                    ):

                        st.markdown(
                            """
                            The ranking engine combines four components:

                            | Component | Weight |
                            |---|---:|
                            | Event credibility | 50% |
                            | Source strength | 15% |
                            | Observed market reaction | 25% |
                            | Sentiment alignment | 10% |

                            Missing components are handled through the ranking
                            engine's available-data weighting. Credibility
                            guardrails limit the scores of low-credibility events.

                            **Important distinctions:**

                            - Event credibility measures the strength of the
                              underlying event evidence.
                            - Source strength measures editorial publisher
                              diversity and wire-service presence.
                            - Market reaction measures observed price movement
                              and market activity.
                            - Sentiment alignment compares retrospective asset sentiment
                              with the raw three-observation return.
                            - Market observation status indicates whether
                              enough post-event data exists.
                            """
                        )

                        st.caption(
                            "A high intelligence score is not proof of a "
                            "market-moving event. Daily market bars cannot isolate "
                            "precise intraday reactions, and observed associations "
                            "do not establish causation or predict future returns."
                        )

        except (
            OSError,
            pd.errors.ParserError,
            KeyError,
            ValueError,
            TypeError,
        ) as exc:

            st.error(
                f"Could not load the Event Intelligence Feed: {exc}"
            )



def data_quality():
    q = read_data("news_quality_report.csv", ["asset", "quality_status", "quality_flag"])
    if q is None:
        return
    total=len(q)
    cols=st.columns(4)
    cols[0].metric("Quality report records", f"{total:,}")
    for col,label in zip(cols[1:], ["Keep","Review","Exclude"]):
        n=int(q["quality_status"].eq(label).sum())
        col.metric(label,f"{n:,}",f"{n/total:.1%} of report" if total else None,delta_color="off")
    st.caption("Only Keep enters production narrative discovery. Review is unresolved, not a negative label. These counts do not measure accuracy.")
    if (DATA_DIR/"news_quality_report.csv").stat().st_mtime_ns < SCORED_FILE.stat().st_mtime_ns if SCORED_FILE.exists() else False:
        st.warning("Quality report is older than the scored archive.")
    counts=q.groupby(["asset","quality_status"]).size().reset_index(name="Records")
    if not counts.empty:
        st.plotly_chart(px.bar(counts,x="asset",y="Records",color="quality_status",barmode="stack",color_discrete_map={"Keep":"#16a34a","Review":"#d97706","Exclude":"#dc2626"},title="Quality decisions by asset"),use_container_width=True)
    flags=q[q["quality_status"].ne("Keep")].groupby(["quality_status","quality_flag"]).size().reset_index(name="Records").sort_values("Records",ascending=False)
    st.subheader("Filtering reasons")
    show_table(flags,"quality_reasons")
    if "asset_relevance" in q.columns:
        st.subheader("Rule-based asset relevance")
        show_table(q["asset_relevance"].value_counts(dropna=False).rename_axis("Relevance").reset_index(name="Records"),"relevance_counts")
    st.subheader("Inspect quality decisions")
    left,right=st.columns(2)
    status=left.selectbox("Quality status",["All","Keep","Review","Exclude"])
    ticker=right.selectbox("Asset",["All"]+sorted(q["asset"].dropna().astype(str).unique().tolist()),key="quality_asset")
    view=q.copy()
    if status!="All": view=view[view["quality_status"].eq(status)]
    if ticker!="All": view=view[view["asset"].astype(str).eq(ticker)]
    fields=[c for c in ["asset","title","source_name","quality_status","quality_flag","asset_relevance","relevance_reason","url"] if c in view.columns]
    show_table(view[fields],"quality_records",height=380)
    st.subheader("Experimental semantic relevance audit")
    st.caption("Advisory only; similarity is not probability. No audit prediction is applied to production automatically.")
    audit=read_data("semantic_relevance_audit.csv",["suggested_relevance"],optional=True)
    if audit is None:
        st.info("Run python semantic_relevance_audit.py to create an optional audit snapshot.")
    else:
        path=DATA_DIR/"semantic_relevance_audit.csv"
        st.caption("Audit file modified: "+datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")+" (local time)")
        if path.stat().st_mtime_ns < (DATA_DIR/"news_quality_report.csv").stat().st_mtime_ns:
            st.warning("Audit predates the current quality report. It is an older snapshot; rerun the audit before comparing counts.")
        show_table(audit["suggested_relevance"].value_counts(dropna=False).rename_axis("Recommendation").reset_index(name="Records"),"semantic_summary")
        fields=[c for c in ["asset","title","positive_similarity","negative_similarity","similarity_margin","suggested_relevance","audit_reason","human_label"] if c in audit.columns]
        show_table(audit[fields],"semantic_audit",height=350)


def system_health():
    st.caption("File checks detect missing, unreadable and potentially stale outputs. They do not prove model accuracy or pipeline correctness.")
    dependencies={"news_scored.csv":["news_raw.csv"],"news_quality_report.csv":["news_scored.csv"],"narratives.csv":["news_quality_report.csv"],"narrative_articles.csv":["news_quality_report.csv"],"source_intelligence.csv":["narrative_articles.csv"],"validated_articles_v4.csv":["source_intelligence.csv","narrative_articles.csv"],"validated_narratives_v4.csv":["source_intelligence.csv","narrative_articles.csv"],"event_impact_report.csv":["validated_articles_v4.csv","validated_narratives_v4.csv","market_prices.csv"],"event_intelligence_ranking.csv":["event_impact_report.csv"]}
    rows=[]
    for name in FILES:
        path=DATA_DIR/name
        row={"Dataset":name,"Rows":None,"Modified (local)":"—","Size (KB)":None,"Status":"Missing"}
        if path.exists():
            stat=path.stat()
            row.update({"Modified (local)":datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),"Size (KB)":round(stat.st_size/1024,1)})
            frame=read_data(name,optional=True)
            row["Rows"]=len(frame) if frame is not None else None
            deps=dependencies.get(name,[])
            if frame is None: row["Status"]="Unreadable"
            elif frame.empty: row["Status"]="Empty — inspect"
            elif any(not (DATA_DIR/d).exists() for d in deps): row["Status"]="Missing dependency"
            elif any((DATA_DIR/d).stat().st_mtime_ns>stat.st_mtime_ns for d in deps): row["Status"]="Potentially stale"
            else: row["Status"]="Available"
        rows.append(row)
    health=pd.DataFrame(rows)
    cols=st.columns(3)
    cols[0].metric("Expected datasets",len(FILES))
    cols[1].metric("Available",int(health["Status"].eq("Available").sum()))
    cols[2].metric("Needs inspection",int(health["Status"].ne("Available").sum()))
    show_table(health,"system_health")
    st.subheader("Update history")
    result=st.session_state.get("last_pipeline_result")
    if result:
        st.write("Last dashboard-triggered update:",result["finished"])
        if result["returncode"]==0: st.success("Pipeline exited successfully.")
        else: st.error(f"Pipeline failed (exit {result['returncode']}). Staged results are published only after all stages and validation pass. Check the run log below.")
        with st.expander("Pipeline output",expanded=result["returncode"]!=0):
            st.code((result.get("output") or "No output captured.")[-24000:])
            st.download_button("Download full pipeline log",result.get("output") or "",file_name="pipeline_log.txt")
    else:
        st.info("No pipeline run captured in this browser session. Terminal runs are not recorded here.")


def methodology():
    st.markdown("""
### Architecture
MarketLens AI is a local, retrospective financial-news research platform, tracking seven US stocks and five cryptocurrencies plus an S&P 500 comparison series.

1. Google News RSS collection and incremental FinBERT headline sentiment.
2. Historical daily market data via yfinance.
3. Rule-based quality and ticker relevance filtering (Keep / Review / Exclude).
4. Sentence Transformer embeddings (`all-MiniLM-L6-v2`) and DBSCAN narrative discovery.
5. Publisher classification, attribution and duplicate-aware source intelligence.
6. Heuristic narrative validation and event–asset market reaction analysis.
7. Composite intelligence ranking and evidence exploration.

The automated pipeline has nine executable stages. The semantic relevance audit is separate and experimental.

### Event validation
| Component | Maximum points |
|---|---:|
| Coverage | 25 |
| Publisher diversity | 20 |
| Recency | 20 |
| Sentiment consistency | 10 |
| Event specificity | 15 |
| Source evidence | 10 |

Full-narrative sentiment and event credibility are retrospective. They include counted coverage across all linked assets. The first counted asset article anchors the reaction. Duration runs from first to last counted publication. Flags compare publication times with the third and seventh actual post-event closes. Later evidence stays in the scores.

Only bars closed by collection enter market analysis. Crypto closes at the following UTC midnight. US equities and the benchmark use 16:00 New York time, conservatively including early-close days. Older files use their modification time as an estimate. Excluding an unfinished bar can delay event measurement, remove reaction and alignment inputs, or leave a seven-observation window partial. Available weights are renormalised.

Raw returns measure the asset alone. Stock return magnitude uses excess return, while volatility adjustment and sentiment alignment use raw returns. Alignment compares the sign of retrospective asset-specific sentiment with the raw return over three observations.

Publisher classification does not establish independent ownership, source reliability or factual truth. Narrative labels are machine-generated keywords, not verified event titles.

### Intelligence ranking
| Component | Weight |
|---|---:|
| Event credibility | 50% |
| Source strength | 15% |
| Observed market reaction | 25% |
| Sentiment alignment | 10% |

Missing components are omitted and available weights renormalised. Events below 35 credibility points are capped at 44.9; events below 50 are capped at 54.9. Score coverage reports the availability of ranking inputs. Three post-event observations can support a market-reaction score, while a complete market window requires seven.

### Market observations
Event-day return is baseline close to event-session close. Subsequent returns start from event-session close and use 1, 3 or 7 available observations, not necessarily calendar days. US stock event timing uses New York time; pre-market news may use the same session, while during/after-market news uses the next session. Crypto uses the next UTC daily observation. US stock excess returns subtract the S&P 500 return across matching dates. Crypto does not use that benchmark. Volatility-adjusted returns are descriptive, not statistical significance tests.

### Limitations and responsible interpretation
- Headline sentiment is not asset-specific price direction, nor is a semantic similarity a calibrated probability.
- Quality filtering can reject relevant items or retain irrelevant ones. Review items are excluded from production clustering.
- DBSCAN can leave many articles unclustered; cluster IDs and scores can change across rebuilds.
- News archives can contain duplicate, syndicated, incomplete or inaccurate reports. Supporting headlines are evidence for investigation, not verified claims.
- The radar uses same-UTC-date comparisons and small rolling baselines; dates can differ across assets. Daily bars cannot isolate precise intraday reactions.
- Overlapping event windows and market-wide movements can confound associations. Retrospective ranking uses later price observations and must not be treated as a real-time prediction or backtest.
- No out-of-sample prediction performance or calibrated classifier accuracy has been established.

This project is for research and education, not investment advice.
""")


def update_controls():
    with st.sidebar:
        st.title("MarketLens AI")
        st.caption("RESEARCH TERMINAL  /  V1.0")
        page=st.radio("Workspace",PAGES,key="workspace")
        st.divider()
        if st.button("Reload saved datasets",use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        blocker=live_update_blocker()
        if blocker:
            st.info(blocker)
        if st.button("Run full 9-stage pipeline",use_container_width=True,type="primary",disabled=bool(blocker)) and not blocker:
            script=ROOT/"update_pipeline.py"
            if not script.exists():
                st.error("update_pipeline.py not found.")
            else:
                with st.spinner("Running all nine pipeline stages…"):
                    try:
                        env=dict(os.environ,PYTHONIOENCODING="utf-8")
                        result=subprocess.run([sys.executable,"-u",str(script)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",env=env,check=False)
                        st.session_state["last_pipeline_result"]={"returncode":result.returncode,"output":result.stdout or "","finished":datetime.now().isoformat(timespec="seconds")}
                    except OSError as exc:
                        st.session_state["last_pipeline_result"]={"returncode":1,"output":str(exc),"finished":datetime.now().isoformat(timespec="seconds")}
                    st.cache_data.clear()
                st.rerun()
        result=st.session_state.get("last_pipeline_result")
        if result:
            if result["returncode"]==0: st.success("Last pipeline run completed.")
            else: st.error("Last pipeline run failed. See System Health.")
        st.caption("Saved daily market data · Not a live trading terminal")
    return page


page=update_controls()
st.caption("MARKETLENS AI  /  FINANCIAL INTELLIGENCE WORKSPACE")
st.title(page)
if page!="System Health" and st.session_state.get("last_pipeline_result",{}).get("returncode",0)!=0:
    st.warning("The last pipeline run failed. Saved data may be out of date. See System Health for details.")
PAGERS={"Market Overview":overview,"Event Intelligence":event_intelligence,"Narrative Radar":narrative_radar,"Asset Explorer":asset_explorer,"Data Quality":data_quality,"System Health":system_health,"Methodology":methodology}
PAGERS[page]()
st.divider()
st.caption("MarketLens AI V1.0 · Retrospective research only · No verified predictions or causal attribution")

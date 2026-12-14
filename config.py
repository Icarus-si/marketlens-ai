"""Shared configuration for the sentiment dashboard."""

from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env")

TICKER_ALIASES = {
    "AAPL": ["AAPL", "Apple Inc"],
    "TSLA": ["TSLA", "Tesla"],
    "NVDA": ["NVDA", "NVIDIA"],
    "MSFT": ["MSFT", "Microsoft"],
    "AMZN": ["AMZN", "Amazon"],
    "META": ["META", "Meta Platforms"],
    "GOOGL": ["GOOGL", "GOOG", "Alphabet"],
    "BTC": ["BTC", "Bitcoin"],
    "ETH": ["ETH", "Ethereum", "Ether"],
    "SOL": ["SOL", "Solana"],
    "DOGE": ["DOGE", "Dogecoin"],
    "XRP": ["XRP", "Ripple"],
}

REDDIT_CLIENT_ID = ""
REDDIT_CLIENT_SECRET = ""
REDDIT_USER_AGENT = "sentiment-dashboard/0.1"

NEWS_PROVIDER = "gdelt"
NEWS_API_KEY = ""

"""Financial News Quality Engine V2.1: headline quality and asset relevance.

Preserves original records and downstream quality_status/quality_flag fields.
Only Keep records should enter narrative discovery. Review is not verification.
"""
import re
import unicodedata
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / 'data/news_scored.csv'
OUTPUT_FILE = ROOT / 'data/news_quality_report.csv'

ASSET_NAMES = {
    'AAPL': r'\bapple\b|\biphone\b|\bipad\b|\bmacbook\b|\bcupertino\b',
    'TSLA': r'\btesla\b|\bcybertruck\b',
    'NVDA': r'\bnvidia\b|\bjensen huang\b|\bgeforce\b',
    'MSFT': r'\bmicrosoft\b|\bazure\b|\bxbox\b|\bwindows\s+(?:10|11|12)\b|\bsatya nadella\b',
    'AMZN': r'\bamazon\b|\baws\b|\bamazon web services\b|\bjeff bezos\b',
    'META': r'\bmeta platforms\b|\bfacebook\b|\binstagram\b|\bwhatsapp\b|\bmark zuckerberg\b',
    'GOOGL': r'\bgoogle\b|\balphabet\b|\byoutube\b|\bsundar pichai\b',
    'BTC': r'\bbitcoin\b',
    'ETH': r'\bethereum\b|\bether\b',
    'SOL': r'\bsolana\b',
    'DOGE': r'\bdogecoin\b',
    'XRP': r'\bxrp\b|\bripple labs\b',
}
CRYPTO = {'BTC','ETH','SOL','DOGE','XRP'}
FINANCE = r'\b(?:stock|stocks|shares|share price|earnings|revenue|investors?|investment|market cap|nasdaq|nyse|etfs?|trading|token|tokens|crypto(?:currency|currencies)?|blockchain|wallet|on.chain|futures|price|rally|outflows?|inflows?|dividend|valuation|quarterly|profit|loss|merger|acquisition|sec|exchange)\b'
CRYPTO_CONTEXT = r'\b(?:crypto(?:currency|currencies)?|blockchain|tokens?|etfs?|wallets?|defi|on.chain|staking|stablecoins?|altcoins?|memecoins?|bitcoin|ethereum|solana|dogecoin|trading|price|rally|outflows?|inflows?)\b'
# Context-dependent company names, rather than automatic exact matches.
AMBIGUOUS_NAMES = {'AAPL': r'\bapple\b', 'AMZN': r'\bamazon\b', 'GOOGL': r'\balphabet\b', 'ETH': r'\bether\b'}
STRONG_NAMES = {**ASSET_NAMES,
    'AAPL': r'\b(?:iphone|ipad|macbook|cupertino|apple inc|apple intelligence|apple watch|apple music|apple tv|apple app store|apple ceo|apple unveils|apple launches)\b',
    'AMZN': r'\b(?:aws|amazon web services|amazon prime|amazon\.com|amazon inks|amazon launches|amazon ceo|jeff bezos)\b',
    'GOOGL': r'\b(?:google|youtube|sundar pichai|alphabet inc)\b',
    'ETH': r'\bethereum\b',
}
# Apply to normalized headline body (not publisher suffix).
EXCLUDE = {
    'Options listing': [
        r'\b[a-z]{1,6}\d{6}[cp]\d{8}\b',
        r'\b(?:call|put)\b.*\b(?:interactive stock chart|stock price\s*,\s*news\s*,\s*quote|seasonal returns chart)\b',
        r'\boptions? chain\b.*\b(?:chart|quote|data|history)\b',
        r'^.{0,60}\boptions? chain\s*$',
    ],
    'Basic quote / price page': [
        r'\bstock price\s*,\s*news\s*,\s*quote\s*(?:,\s*)?(?:and|&)\s*history\b',
        r'\bstock quote price and forecast\b',
        r'\blive price\s*,\s*news\s*,\s*chart\s*(?:and|&)\s*price history\b',
        r'\bshare price\s*\|',
        r'^.{1,45}\b(?:share price today|stock price today|live price|historical data|price history)\s*$',
        r'^current price of .{1,65}\s+for\s+.{1,45}\b20\d{2}\s*$',
    ],
    'Historical market data page': [r'\bdownload historical prices\b', r'\bhistorical data\s*(?:\||$)', r'\bprice history\s*(?:\||$)'],
    'Crypto conversion page': [r'^convert\s+[\d,.]+\s+.{1,75}\s+to\s+.{1,45}$'],
    'Institutional flow data page': [r'\binstitutional flow (?:at|in)\b',r'\boptions money is in\b',r'\bmore in puts since the premarket\b',r'^.{0,40}\bunusual trades\s*$'],
    'Seasonal returns page': [r'\bseasonal returns chart\b',r'\bseasonal returns\b.*\bchart\b'],
    'Prediction market directory': [r'\bdogecoin prediction markets\s*$',r'\bprediction markets\b.*\b(?:best sites|platforms)\b'],
    'Live cryptocurrency price page': [r'\b(?:live price|price today)\b.*\b(?:market cap|price chart)\b',r'\bprice\s*\([^)]*\).*?\blive price\b'],
}
REVIEW = {
    'Generic price prediction / forecast': [
        r'\b(?:price prediction|price forecast|price target prediction)\b',
        r'\bwhat (?:could|will)\b.*\bbe worth\b',
        r'\bhow much\b.*\bneed\b.*\bmillionaire\b',
        r'\bworth by 20\d{2}\b',r'\bwhere will .+ be by 20\d{2}\b',
        r'\bforecast for 20\d{2}\b',r'\bwhat would it take\b.*\b(?:reach|hit)\b',
    ],
}
PATTERNS = {k: [(reason, re.compile(p, re.I)) for reason, ps in d.items() for p in ps] for k,d in [('Exclude',EXCLUDE),('Review',REVIEW)]}

def normalize(value):
    if pd.isna(value):
        return ''
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(value))).strip().casefold()

def headline_body(title, source):
    # Only remove a matching publisher suffix, not an arbitrary final phrase.
    title, source = normalize(title), normalize(source)
    if source:
        for sep in (' - ', ' – ', ' — ', ' | '):
            suffix = sep + source
            if title.endswith(suffix):
                return title[:-len(suffix)].strip()
    # Google News commonly uses a final spaced hyphen before publisher.
    # Do not remove it if publisher metadata is unavailable or differs.
    return title

def relevance(body, asset):
    if asset not in ASSET_NAMES:
        return 'Uncertain', 'Unsupported or missing asset'
    finance = bool(re.search(FINANCE, body))
    # Clear collisions take precedence over generic financial context.
    if asset == 'SOL' and not re.search(r'\bsolana\b', body) and re.search(r'\basx\s*:\s*sol\b|\bsoul patts\b|\bwashington h soul pattinson\b', body):
        return 'Mismatch', 'SOL refers to an Australian listed company'
    if asset == 'AMZN' and re.search(r'\b(?:amazon rainforest|amazon river|amazon basin|amazonian|amazon[’\']s xingu)\b', body) and not re.search(r'\b(?:aws|amazon\.com|amazon web services|amazon prime|amzn)\b', body):
        return 'Mismatch', 'Amazon geographical reference'
    # Company operations can be relevant without stock-market vocabulary.
    corporate_context = r'\b(?:employees?|layoffs?|laid off|jobs?|workers?|board|cto|ceo|executives?|officers?|regulation|regulators?|lawsuits?|antitrust|grants?|shoppers?|retail|customers?|products?|services?|launch(?:es|ed)?|accounts?|fact.checking|social media|advertis(?:ing|ers?)|platforms?|crackdown|detection tools|data cent(?:er|re)s?|cloud|ai agents?)\b'
    if asset == 'AMZN' and re.search(r'\bamazon\b', body) and (re.search(corporate_context, body) or re.search(r'\b(?:braket|goodreads|kindle|alexa|creative skills accelerator)\b', body)):
        return 'Matched', 'Amazon business or product context'
    if asset == 'META' and re.search(r'\bmeta\b', body) and (re.search(corporate_context, body) or re.search(r'\bandrew bosworth\b', body)) and not re.search(r'\b(?:meta.analysis|meta.analyses|meta.description|meta.tags?|meta.game|meta.learning)\b', body):
        return 'Matched', 'Meta business or platform context'
    if asset == 'GOOGL' and re.search(r'\balphabet\b', body) and re.search(r'\b(?:nvidia|microsoft|apple|google|amazon|market cap|trillion|valuation)\b', body):
        return 'Matched', 'Alphabet in corporate context' 
    # Explicitly disambiguate observed false matches. Do not reject an
    # otherwise relevant story merely because it also mentions these names.
    strong = bool(re.search(STRONG_NAMES[asset], body))
    if strong:
        return 'Matched', 'Asset name or recognised alias'
    ticker = r'(?<![a-z0-9])' + re.escape(asset.lower()) + r'(?![a-z0-9])'
    if asset == 'GOOGL':
        ticker = r'(?<![a-z0-9])(?:googl|goog)(?![a-z0-9])'
    if asset == 'SOL' and re.search(r'\b(?:cleo sol|sol campbell|gpt[ -]?(?:6(?:\.\d+)?[ -]?)?sol|claude vs gpt sol)\b', body):
        return 'Mismatch', 'SOL ticker collision: unrelated name'
    if asset == 'DOGE' and re.search(r'\b(?:department of government efficiency|government efficiency|doge cuts)\b', body) and not re.search(CRYPTO_CONTEXT, body):
        return 'Uncertain', 'DOGE may refer to government agency'
    if re.search(ticker, body):
        if asset in CRYPTO:
            if re.search(CRYPTO_CONTEXT, body):
                return 'Matched', 'Ticker with cryptocurrency context'
            return 'Uncertain', 'Ambiguous crypto ticker without context'
        if asset == 'META' and not finance:
            return 'Uncertain', 'Ambiguous META mention'
        return 'Matched', 'Stock ticker'
    if asset in AMBIGUOUS_NAMES and re.search(AMBIGUOUS_NAMES[asset], body):
        if finance and not (asset == 'ETH' and not re.search(CRYPTO_CONTEXT, body)):
            return 'Matched', 'Company or currency name with financial context'
        return 'Uncertain', 'Ambiguous asset name'
    if asset == 'XRP' and re.search(r'\bripple\b', body) and re.search(CRYPTO_CONTEXT, body):
        return 'Matched', 'Ripple with cryptocurrency context'
    return 'Uncertain', 'No explicit asset reference in headline'

def classify_headline(title, asset, source=''):
    body = headline_body(title, source)
    asset = str(asset).strip().upper()
    rel, evidence = relevance(body, asset)
    if not body:
        return 'Exclude', 'Missing headline', rel, evidence
    for reason, pattern in PATTERNS['Exclude']:
        if pattern.search(body):
            return 'Exclude', reason, rel, evidence
    # Distinguish a timed market listing from journalism about Robinhood.
    if 'prediction market' in body and ('robinhood' in normalize(source) or 'robinhood' in body):
        if re.search(r'\b\d{1,2}(?::\d{2})?\s*(?:am|pm|est|edt|utc)\b|\b\d+\s*min\b|\bprice on\b', body):
            return 'Exclude', 'Timed Robinhood prediction market listing', rel, evidence
    if rel == 'Mismatch':
        return 'Exclude', 'Unrelated asset / ticker collision', rel, evidence
    if rel != 'Matched':
        return 'Review', 'Asset relevance uncertain', rel, evidence
    for reason, pattern in PATTERNS['Review']:
        if pattern.search(body):
            return 'Review', reason, rel, evidence
    return 'Keep', 'No issue detected', rel, evidence

def self_test():
    cases = [
        ('GOOGL Nov 2026 282.500 call (GOOGL261125C00282500) Stock Price, News, Quote & History','GOOGL','Exclude'),
        ('Apple Inc. (AAPL) stock price, news, quote and history','AAPL','Exclude'),
        ('Current price of Ethereum for Nov. 24, 2026','ETH','Exclude'),
        ('Cleo Sol: Gentlewoman Album Review','SOL','Exclude'),
        ('Arsenal legend Sol Campbell inducted into Premier League Hall of Fame','SOL','Exclude'),
        ('Claude vs GPT Sol: GPT-6.2 Sol vs Claude Sonnet','SOL','Exclude'),
        ('Solana Makes $1B a Year but Nobody Knows','SOL','Keep'),
        ('Tesla to pull the plug on Cybertruck after years of poor sales','TSLA','Keep'),
        ('Nvidia restores Jensen Huang as company leader','NVDA','Keep'),
        ('Microsoft calls for legal limits on dangerous AI tools','MSFT','Keep'),
        ('Solana Price Forecast: ETF outflows reach one-month high','SOL','Review'),
        ('Amazon Inks Major Creator Deal With Kai Cenat','AMZN','Keep'),
        ('Robinhood expands prediction market business','DOGE','Review'),
        ('Dogecoin price on Dec 8, 2026 at 10pm EST Prediction Market','DOGE','Exclude'),
        ('What would it take for XRP to reach $100?','XRP','Review'),
        ('Apple pie recipe','AAPL','Review'),
        ('Why Bitcoin keeps falling','SOL','Review'),
        ('Using AI agents with Amazon Braket','AMZN','Keep'),
        ('Amazon confirms Good Reads employees laid off','AMZN','Keep'),
        ('Amazon puts up $40,000 grants to open creative doors','AMZN','Keep'),
        ('Meta board changes officer designation for CTO Andrew Bosworth','META','Keep'),
        ('Australia frets over Meta halt to US fact-checking','META','Keep'),
        ('Meta rolls out new detection tools as 1.8m accounts are removed in crackdown','META','Keep'),
        ('Amazon’s Xingu Communities Face a Humanitarian Crisis','AMZN','Exclude'),
        ('How Did Soul Patts (ASX:SOL) Post a 28th Straight Year of Higher Ordinary Dividends','SOL','Exclude'),
        ("Apple's $5 Trillion Crown Looks Shaky as Nvidia and Alphabet Close In",'GOOGL','Keep'),
        ('Amazon rainforest biodiversity study','AMZN','Exclude'),
        ('Meta-analysis of clinical trials','META','Review'),
    ]
    for title, asset, expected in cases:
        actual = classify_headline(title, asset, 'Robinhood' if '10pm' in title else '')[0]
        assert actual == expected, (title, expected, actual)
    print(f'Self-tests passed: {len(cases)}/{len(cases)}', flush=True)

def main():
    self_test()
    df = pd.read_csv(INPUT_FILE)
    missing = {'title','asset'} - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    source = df['source_name'] if 'source_name' in df else pd.Series('', index=df.index)
    results = [classify_headline(t,a,s) for t,a,s in zip(df['title'],df['asset'],source)]
    cols = ['quality_status','quality_flag','asset_relevance','relevance_reason']
    df[cols] = pd.DataFrame(results, columns=cols, index=df.index)
    # Atomic replacement prevents a failed write from destroying prior report.
    temp = OUTPUT_FILE.with_suffix('.csv.tmp')
    df.to_csv(temp, index=False)
    temp.replace(OUTPUT_FILE)
    print('\n========== FINANCIAL NEWS QUALITY ENGINE V2.1 ==========')
    print(f'Total articles: {len(df):,}')
    for status in ('Keep','Review','Exclude'):
        count = int(df['quality_status'].eq(status).sum())
        print(f'{status}: {count:,} ({100*count/max(len(df),1):.1f}%)')
    print('\nAsset relevance:')
    print(df['asset_relevance'].value_counts().to_string())
    print('\nQuality status by asset:')
    print(pd.crosstab(df['asset'],df['quality_status']).to_string())
    flagged = df[df['quality_status'].ne('Keep')]
    print('\nFlagged categories:')
    print(flagged.groupby(['quality_status','quality_flag']).size().to_string())
    for status in ('Exclude','Review'):
        print(f'\nSample {status} headlines (up to 20):')
        print(flagged[flagged['quality_status'].eq(status)][['asset','title','quality_flag','relevance_reason']].head(20).to_string(index=False))
    print(f'\nReport saved to: {OUTPUT_FILE}')
    print('Review means uncertain, not necessarily irrelevant. Headline rules do not verify factual accuracy.')

if __name__ == '__main__':
    main()

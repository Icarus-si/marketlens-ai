"""Experimental semantic asset relevance audit. Never modifies the quality report."""
from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'data' / 'news_quality_report.csv'
OUTPUT = ROOT / 'data' / 'semantic_relevance_audit.csv'
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
# Heuristic starting thresholds, NOT calibrated probabilities.
MIN_POSITIVE = 0.42
MIN_NEGATIVE = 0.48
MARGIN = 0.12

PROFILES = {
'AAPL': (['Apple Inc iPhone Mac iPad iOS technology business', 'Apple stock earnings valuation investment', 'Apple artificial intelligence Siri software regulation'], ['apple fruit orchard recipes nutrition', 'Apple TV movie review unrelated to corporate business']),
'AMZN': (['Amazon.com ecommerce retail advertising business', 'Amazon AWS cloud computing EC2 Aurora Transcribe', 'Amazon corporate employees contracts Prime Video investment'], ['Amazon rainforest river indigenous communities geography', 'unrelated shopping product reviews and discounts']),
'BTC': (['Bitcoin BTC cryptocurrency mining digital asset', 'Bitcoin ETF institutional holdings wallets trading', 'Bitcoin price market investment'], ['BTC Health Australian medical device company', 'unrelated generic technology or finance']),
'DOGE': (['Dogecoin DOGE cryptocurrency meme coin trading', 'Dogecoin token price blockchain ETF wallets'], ['Department of Government Efficiency DOGE federal spending workforce USAID', 'government budget cuts taxpayer administrative leave']),
'ETH': (['Ethereum ETH Ether cryptocurrency blockchain smart contracts', 'Ethereum staking wallets ETF holdings crypto market'], ['ETH Zurich Swiss university academic research teaching', 'unrelated athletic performance university campus']),
'GOOGL': (['Alphabet Google corporate earnings stock investment debt', 'Google Gemini AI search advertising YouTube cloud computing', 'Alphabet technology company regulation acquisition'], ['alphabet letters literacy education', 'unrelated company earnings conference']),
'META': (['Meta Platforms Facebook Instagram WhatsApp social media business', 'Meta AI Quest smart glasses privacy regulation advertising', 'Meta corporate stock investment data centers AI chips'], ['medical systematic review meta analysis clinical trials', 'gaming metagame unrelated meta terminology']),
'MSFT': (['Microsoft corporation Windows Azure cloud computing', 'Microsoft Dynamics 365 Copilot Surface software AI research', 'Microsoft corporate stock earnings security products'], ['unrelated general technology news', 'personal wealth ranking without company operations']),
'NVDA': (['Nvidia NVIDIA Jensen Huang GPU semiconductor business', 'Nvidia AI chips Blackwell Rubin export controls', 'Nvidia corporate stock earnings technology regulation'], ['unrelated political scandal without Nvidia context', 'generic stock market technology news']),
'SOL': (['Solana SOL cryptocurrency blockchain token', 'Solana crypto trading wallets validators ETF decentralized finance'], ['Sol Campbell football player Sol Ruca wrestling', 'Rufus Du Sol music band Cleo Sol singer', 'Costa del Sol tourism Spain', 'Soul Patts ASX SOL Australian investment company', 'GPT Sol OpenAI artificial intelligence model', 'Sol-Gel pharmaceutical skin cancer treatment']),
'TSLA': (['Tesla TSLA electric vehicles automotive business', 'Tesla Cybertruck Model Y autonomous driving robotaxi', 'Tesla corporate earnings stock Elon Musk business merger'], ['unrelated electric current physics history Nikola Tesla', 'Elon Musk personal life or SpaceX news without Tesla link', 'unrelated car company news']),
'XRP': (['XRP Ripple cryptocurrency blockchain token payments', 'Ripple Labs RLUSD custody Brad Garlinghouse financial technology', 'XRP token trading digital assets'], ['ripple effect metaphor healthcare politics', 'water waves ripples unrelated physical phenomenon']),
}
# Narrow, explicit collisions only. Applied to headline rather than publisher suffix.
COLLISIONS = {
'DOGE': r'\b(?:department of government efficiency|DOGE cuts|DOGE slashed|DOGE cost taxpayers|DOGE case|DOGE.*(?:federal workforce|USAID|FAA ground stop|administrative leave))\b',
'ETH': r'\bETH\s+(?:Z[üu]rich|Learning Factory)\b',
'BTC': r'\bBTC Health\b|\bASX\s*:\s*BTC\b',
'SOL': r'\b(?:Sol Campbell|Sol Ruca|Cleo Sol|R[ÜU]F[ÜU]S DU SOL|Costa del Sol|Mikaili Sol|Sol-Gel|Soul Patts|ASX\s*:\s*SOL|GPT.{0,25}\bSol\b)\b',
'META': r'\bmeta[- ]analysis\b',
'XRP': r'\bripple effects?\b|\bripple across\b',
'AMZN': r'\bAmazon(?: rainforest| river| basin|[’\']s Xingu)\b|\blost in Amazon\b',
}
# A collision can coexist with actual asset coverage. Explicit asset anchors prevent
# automatic negative suggestions in those cases.
ANCHORS = {'DOGE':r'\bdogecoin\b', 'ETH':r'\b(?:ethereum|ether)\b', 'BTC':r'\bbitcoin\b', 'SOL':r'\bsolana\b', 'META':r'\b(?:Meta Platforms|Facebook|Instagram|WhatsApp)\b', 'XRP':r'\b(?:XRP|Ripple Labs|RLUSD)\b', 'AMZN':r'\b(?:Amazon\.com|AWS|Amazon Web Services)\b'}

def collision(asset, headline):
    return bool(asset in COLLISIONS and re.search(COLLISIONS[asset], headline, re.I) and not re.search(ANCHORS[asset], headline, re.I))

def recommend(asset, headline, positive, negative):
    if collision(asset, headline):
        return 'Likely irrelevant', 'Explicit non-asset meaning; inspect before exclusion'
    if positive >= MIN_POSITIVE and positive-negative >= MARGIN:
        return 'Likely relevant', 'Positive profile similarity and margin passed'
    if negative >= MIN_NEGATIVE and negative-positive >= MARGIN:
        return 'Likely irrelevant', 'Negative profile similarity and margin passed'
    return 'Uncertain', 'Insufficient semantic separation'

def main():
    df = pd.read_csv(INPUT)
    required = {'asset','title','quality_status','quality_flag'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {sorted(required-set(df.columns))}')
    audit = df.loc[(df.quality_status == 'Review') & (df.quality_flag == 'Asset relevance uncertain')].copy()
    audit.insert(0, 'source_row_index', audit.index)
    audit.reset_index(drop=True, inplace=True)
    audit['asset'] = audit.asset.astype(str).str.upper().str.strip()
    # Remove only the exact publisher suffix when available; do not remove arbitrary hyphenated text.
    def clean(row):
        title = str(row['title']).strip() if pd.notna(row['title']) else ''
        source = str(row.get('source_name','')).strip()
        suffix = ' - '+source
        if source and title.casefold().endswith(suffix.casefold()):
            title = title[:-len(suffix)]
        return title.strip()
    audit['audit_headline'] = audit.apply(clean, axis=1) if len(audit) else pd.Series(dtype=str)
    audit['positive_similarity'] = np.nan
    audit['negative_similarity'] = np.nan
    audit['similarity_margin'] = np.nan
    audit['closest_positive_profile'] = ''
    audit['closest_negative_profile'] = ''
    audit['suggested_relevance'] = 'Uncertain'
    audit['audit_reason'] = 'Missing headline or unsupported asset'
    audit['human_label'] = ''
    print(f'Uncertain asset records to audit: {len(audit):,}', flush=True)
    valid = audit.asset.isin(PROFILES) & audit.audit_headline.ne('')
    if valid.any():
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL, device='cpu')
        indices = audit.index[valid]
        # Headlines are embedded without appending the assigned ticker.
        embeddings = model.encode(audit.loc[indices,'audit_headline'].tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=True)
        positions = {idx:i for i,idx in enumerate(indices)}
        for asset, group in audit.loc[indices].groupby('asset'):
            positives, negatives = PROFILES[asset]
            profiles = model.encode(positives+negatives, normalize_embeddings=True, show_progress_bar=False)
            scores = embeddings[[positions[i] for i in group.index]] @ profiles.T
            for idx, similarities in zip(group.index, scores):
                p = similarities[:len(positives)]
                n = similarities[len(positives):]
                pi, ni = int(p.argmax()), int(n.argmax())
                ps, ns = float(p[pi]), float(n[ni])
                label, reason = recommend(asset, audit.at[idx,'audit_headline'], ps, ns)
                audit.loc[idx, ['positive_similarity','negative_similarity','similarity_margin']] = [ps,ns,ps-ns]
                audit.loc[idx, ['closest_positive_profile','closest_negative_profile','suggested_relevance','audit_reason']] = [positives[pi], negatives[ni], label, reason]
    audit.to_csv(OUTPUT, index=False)
    print('\n========== SEMANTIC RELEVANCE AUDIT V1 ==========')
    print(audit.suggested_relevance.value_counts().to_string())
    print('\nBy asset:')
    print(pd.crosstab(audit.asset, audit.suggested_relevance).to_string())
    # Reproducible samples by predicted class for human evaluation.
    for label, group in audit.groupby('suggested_relevance'):
        print(f'\n--- {label}: sample ---')
        for _, row in group.sample(min(12,len(group)), random_state=42).iterrows():
            print(f"{row.asset} | +sim={row.positive_similarity:.3f} -sim={row.negative_similarity:.3f} | {row.title} | {row.audit_reason}")
    print(f'\nSaved audit only: {OUTPUT}')
    print('Original quality report unchanged. Similarities are not probabilities. Human validation required.')

if __name__ == '__main__':
    main()


import re
import hashlib
from config import DATA_DIR
from pipeline_io import write_csv
import pandas as pd

from collections import defaultdict
from difflib import SequenceMatcher


# ==================================================
# CONFIGURATION
# ==================================================

INPUT_FILE = DATA_DIR / "narrative_articles.csv"
OUTPUT_FILE = DATA_DIR / "source_intelligence.csv"

SIMILARITY_THRESHOLD = 0.90


# ==================================================
# PUBLISHER REGISTRY
# ==================================================
# These categories describe publisher roles.
# They are NOT credibility or accuracy scores.
#
# Editorial classification does not prove that
# publishers are independently owned or verified.
# ==================================================

WIRE_SERVICES = {
    "reuters",
    "associated press",
    "ap news",
    "afp",
    "upi",
}

PLATFORM_PUBLISHERS = {
    "yahoo",
    "yahoo finance",
    "yahoo finance australia",
    "yahoo finance singapore",
    "yahoo finance canada",
    "yahoo finance uk",
    "yahoo finance new zealand",
    "yahoo tech",
    "yahoo news",
    "yahoo news new zealand",
    "yahoo news singapore",
    "tradingview",
    "biggo finance",
    "finance biggo",
    "google finance",
    "moomoo",
    "marketscreener",
    "market screener",
    "market index",
}

CORPORATE_PUBLISHERS = {
    "microsoft",
    "microsoft source",
    "microsoft azure",
    "the official microsoft blog",
    "windows blog",
    "amazon web services",
    "amazon web services aws",
    "aws",
    "about amazon",
    "nvidia",
    "nvidia developer",
    "nvidia newsroom",
    "tesla",
    "apple",
    "alphabet",
    "meta",
    "engineering at meta blog",
    "facebook",
    "intel",
    "coinbase",
    "binance",
    "kucoin",
    "bybit",
    "ethereum",
    "ethereum org",
    "openai",
    "salesforce",
    "grayscale",
    "vaneck",
    "cme group",
    "euronext",
    "department of energy",
    "nasa",
    "uk parliament",
    "commbank",
}

FINANCIAL_COMMENTARY = {
    "the motley fool",
    "24 7 wall st",
    "forbes",
    "forbes australia",
    "forbes middle east",
    "seeking alpha",
    "benzinga",
    "barrons",
    "barron s",
    "bloomberg",
    "bloomberg com",
    "bloomberg law news",
    "fortune",
    "fxstreet",
    "fxempire",
    "fxleaders",
    "kalkine",
    "kalkine media",
    "kalkine ca",
    "kalkine com",
    "traders union",
    "investing",
    "investing australia",
    "investing com",
    "investing com india",
    "investing news network",
    "investinglive",
    "simply wall st",
    "morningstar",
    "marketbeat",
    "marketwatch",
    "barchart",
    "marketscreener com",
    "investor s business daily",
    "global banking finance review",
    "trefis",
    "tipranks",
    "gurufocus",
    "stock traders daily",
    "stockinvest us",
    "stock invest us",
    "value the markets",
    "proactive financial news",
    "livewire markets",
    "realmoney pro",
    "schaeffer s investment research",
    "chartmill",
    "finimize",
    "nerdwallet",
    "investopedia",
    "forex com",
    "litefinance",
    "ig",
    "ig bank",
    "mitrade",
    "pluang",
    "gotrade",
    "onebullex",
    "fundstrat direct",
    "extraetf",
    "etf database",
    "finder com au",
    "switzer com au",
    "stocks down under",
    "na i500",
    "nai500",
    "tradingkey",
    "marketforces africa",
    "beinsure",
    "santiment",
    "glassnode research",
    "tmgm",
    "tradingpedia",
    "crowdfund insider",
    "trellis group",
    "journalarta",
}

CRYPTO_PUBLISHERS = {
    "coindesk",
    "cryptonews",
    "cryptonews net",
    "crypto news",
    "cryptoticker",
    "cryptoticker io",
    "cryptopotato",
    "decrypt",
    "the block",
    "cryptoslate",
    "coin g ape",
    "coingape",
    "coinpedia",
    "cryptobriefing",
    "crypto briefing",
    "coin dcx",
    "coindcx",
    "coinmarketcap",
    "coin gecko",
    "coingecko",
    "cryptorank",
    "cointribune",
    "the defiant",
    "blockworks",
    "bitcoin magazine",
    "crypto news australia",
    "the coin republic",
    "coinpaper",
    "ccn",
    "ccn com",
    "be in crypto",
    "beincrypto",
    "blockchain news",
    "blockonomi",
    "brave new coin",
    "unchainedcrypto",
    "protos",
    "securities io",
    "incrypted",
    "altcoin buzz",
    "tokenpost",
    "www tokenpost com",
    "the cryptonomist",
    "bitbo",
    "holder",
    "holder io",
    "orcarouter",
    "youhodler",
    "elliptic",
    "onebull ex",
    "bloomingbit",
    "kriptofoni",
}

INDEPENDENT_NEWS_PUBLISHERS = {
    "cnbc",
    "the new york times",
    "new york times",
    "wsj",
    "the wall street journal",
    "the financial times",
    "financial times",
    "the guardian",
    "bbc",
    "bbc news",
    "cnn",
    "nbc news",
    "abc news",
    "abc news headlines australian broadcasting corporation",
    "abc news breaking news latest news and videos",
    "australian broadcasting corporation",
    "npr",
    "the washington post",
    "the globe and mail",
    "al jazeera",
    "the verge",
    "techcrunch",
    "the register",
    "business insider",
    "axios",
    "the economist",
    "the independent",
    "the times",
    "the times of india",
    "the times of israel",
    "the straits times",
    "the seattle times",
    "the los angeles times",
    "los angeles times",
    "the denver post",
    "the japan times",
    "the korea times",
    "the national",
    "the australian",
    "the new daily",
    "the saturday paper",
    "news com au",
    "newsweek",
    "time magazine",
    "the hill",
    "fox news",
    "fox business",
    "fox williams",
    "ms now",
    "msnbc",
    "cbc",
    "cna",
    "global news",
    "dw",
    "dw com",
    "euronews",
    "euronews com",
    "ndtv",
    "sbs",
    "rnz",
    "pbs",
    "kqed",
    "opb",
    "oregon public broadcasting",
    "semafor",
    "sem afor",
    "foreign policy journal",
    "foreign policy",
    "the conversation",
    "the information",
    "the next web",
    "the san francisco standard",
    "the telegraph",
    "usa today",
    "south china morning post",
    "the business times",
    "the new stack",
    "geekwire",
    "venturebeat",
    "wired",
    "ars technica",
    "the decoder",
    "fast company",
    "engadget",
    "cnet",
    "gizmodo",
    "mashable",
    "the hacker news",
    "computerworld",
    "tech republic",
    "techrepublic",
    "techradar",
    "pcmag",
    "pcworld",
    "tom s hardware",
    "bleepingcomputer",
    "sc media",
    "security affairs",
    "cybernews",
    "404 media",
    "the record from recorded future news",
    "the publish press",
    "the hollywood reporter",
    "variety",
    "deadline",
    "rolling stone australia",
    "billboard",
    "thewrap",
    "people com",
    "indiewire",
    "afr",
    "sydney morning herald",
    "smh",
    "smh com au",
    "nine",
    "nine com au",
    "7news",
    "news24",
    "wion",
    "anadolu ajansi",
    "le monde",
    "le monde fr",
    "ynetnews",
    "wanted in rome",
    "fijivillage",
    "novinite",
    "novinite com",
    "azernews",
    "caspian post",
    "modern ghana",
    "nacionale",
    "around prague",
    "edsource",
    "crikey",
    "smartcompany",
    "san antonio express news",
    "the san antonio express news",
    "san diego union tribune",
    "detroit free press",
    "cleveland com",
    "ventura county star",
    "san jose inside",
    "al com",
    "action news 5",
    "krdo",
    "wkrn",
    "wsmv",
    "nbc4 washington",
    "abc7 bay area",
    "abc7 new york",
    "clickondetroit",
    "edhat",
    "pulse tasmania",
    "mongabay",
    "britannica",
    "business today malaysia",
    "mezha",
}

SPECIALIST_PUBLISHERS = {
    "techbullion",
    "tech bull ion",
    "techpowerup",
    "windows central",
    "windows latest",
    "appleinsider",
    "macrumors",
    "9to5google",
    "electrek",
    "insideevs",
    "car and driver",
    "carsguide",
    "carexpert",
    "carsales",
    "whichcar",
    "the driven",
    "motortrend",
    "motor1 com",
    "top gear",
    "automotive world",
    "carnewschina",
    "carnewschina com",
    "car sauce",
    "techzine global",
    "hpcwire",
    "medtech dive",
    "construction dive",
    "supply chain dive",
    "freightwaves",
    "spaceflight now",
    "new scientist",
    "nature",
    "phys org",
    "frontiers",
    "new atlas",
    "space",
    "dronelife",
    "road to vr",
    "digital foundry",
    "shacknews",
    "pocket lint",
    "how to geek",
    "makeuseof",
    "lifehacker",
    "pc guide",
    "pcguide",
    "kitguru",
    "neowin",
    "thurrott",
    "thurrott com",
    "redmondmag",
    "infoq",
    "sitepoint",
    "thousandeyes",
    "uc today",
    "cx today",
    "federal news network",
    "securitybrief australia",
    "security brief australia",
    "help net security",
    "the quantum insider",
    "quantum zeitgeist",
    "unite ai",
    "the paypers",
    "energy connects",
    "mining magazine",
    "resource recycling",
    "carboncredits",
    "grist",
    "cleantechnica",
    "impakter",
    "designwanted",
    "ad age",
    "campaign middle east",
    "fashionnetwork",
    "frieze",
    "complex",
    "dj mag",
    "beatportal",
    "sailgp",
    "wwe",
    "pubg battlegrounds",
    "xbox wire",
    "garmin rumors",
    "good e reader",
    "gadget review",
    "the gadgeteer",
    "bgr",
    "extremetech",
    "techeblog",
    "tech eb log",
    "digital watch observatory",
    "the regulatory review",
    "eth z rich",
    "siebel school of computing and data science",
    "international finance corporation",
    "ifc",
    "blackstone chambers",
    "article 19",
    "rsf",
    "scamwatch",
    "taxpayers for common sense",
    "marginal revolution",
    "nieman lab",
    "editor and publisher",
    "media post",
    "medpage today",
    "dermatology times",
    "seafoodsource",
    "the drive",
    "car expert",
    "the spruce",
    "real simple",
    "vogue",
    "haute living",
    "eat this music",
    "electronic groove",
    "we rave you",
    "the music",
    "themusic",
    "tesla oracle",
    "drive",
}


# ==================================================
# ATTRIBUTION DETECTION
# ==================================================

ATTRIBUTION_PATTERNS = {
    "Reuters": [
        r"\breuters reports\b",
        r"\breports by reuters\b",
        r"\baccording to reuters\b",
        r"\bby reuters\b",
        r"\breuters news agency\b",
    ],
    "Bloomberg": [
        r"\bbloomberg news reports\b",
        r"\bbloomberg reports\b",
        r"\breports by bloomberg\b",
        r"\baccording to bloomberg\b",
        r"\bby bloomberg\b",
    ],
    "Associated Press": [
        r"\bassociated press reports\b",
        r"\baccording to the associated press\b",
        r"\bby the associated press\b",
    ],
    "CNBC": [
        r"\bcnbc reports\b",
        r"\baccording to cnbc\b",
        r"\breports by cnbc\b",
    ],
    "Financial Times": [
        r"\bfinancial times reports\b",
        r"\baccording to the financial times\b",
        r"\breports by the financial times\b",
    ],
}


# ==================================================
# NORMALISATION
# ==================================================

def clean_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def normalise_publisher(source):

    source = clean_text(source).lower()

    source = re.sub(
        r"^https?://",
        "",
        source
    )

    source = re.sub(
        r"^www\.",
        "",
        source
    )

    source = re.sub(
        r"\.(com|net|org|io|ca|au|uk)$",
        "",
        source
    )

    source = re.sub(
        r"[^a-z0-9\s]",
        " ",
        source
    )

    return re.sub(
        r"\s+",
        " ",
        source
    ).strip()


def normalise_title(title):

    title = clean_text(title).lower()

    title = re.sub(
        r"\s*[-|]\s*(reuters|cnbc|yahoo finance|bloomberg|tradingview|forbes|the guardian|bbc news)\s*$",
        "",
        title,
    )

    title = re.sub(
        r"[^a-z0-9\s]",
        " ",
        title
    )

    return re.sub(
        r"\s+",
        " ",
        title
    ).strip()


def headline_hash(title):

    normalised = normalise_title(title)

    return hashlib.sha1(
        normalised.encode("utf-8")
    ).hexdigest()[:12]


def extract_date(value):

    if pd.isna(value):
        return ""

    parsed = pd.to_datetime(
        value,
        errors="coerce",
        utc=True
    )

    if pd.isna(parsed):
        return ""

    return parsed.strftime("%Y-%m-%d")


def extract_assets(value):

    if pd.isna(value):
        return frozenset()

    return frozenset(
        item.strip().upper()
        for item in str(value).split(",")
        if item.strip()
    )


# ==================================================
# PUBLISHER CLASSIFICATION
# ==================================================

def classify_publisher(source):

    publisher = normalise_publisher(source)

    if not publisher:

        return (
            "publisher_origin_unknown",
            "low",
            "empty publisher name"
        )

    registries = [
        (WIRE_SERVICES, "wire_service"),
        (PLATFORM_PUBLISHERS, "platform_or_mixed"),
        (CORPORATE_PUBLISHERS, "corporate_primary_source"),
        (FINANCIAL_COMMENTARY, "financial_commentary"),
        (CRYPTO_PUBLISHERS, "crypto_publisher"),
        (INDEPENDENT_NEWS_PUBLISHERS, "independent_news_publisher"),
        (SPECIALIST_PUBLISHERS, "other_specialist_publisher"),
    ]

    for registry, category in registries:

        if publisher in registry:

            return (
                category,
                "high",
                "curated publisher registry"
            )

    return (
        "publisher_origin_unknown",
        "low",
        "not yet in publisher registry"
    )


def classify_independence(publisher_type):

    if publisher_type in {
        "independent_news_publisher",
        "financial_commentary",
        "crypto_publisher",
        "other_specialist_publisher",
        "wire_service",
    }:

        return "editorial_publisher_not_verified_independent"

    if publisher_type in {
        "corporate_primary_source",
        "platform_or_mixed",
    }:

        return "primary_or_distribution_source"

    return "unclassified"


# ==================================================
# ATTRIBUTION DETECTION
# ==================================================

def detect_attribution(title, source):

    title = clean_text(title).lower()
    source = normalise_publisher(source)

    if source in WIRE_SERVICES:
        return ""

    for organisation, patterns in ATTRIBUTION_PATTERNS.items():

        for pattern in patterns:

            if re.search(pattern, title):

                return organisation

    return ""


def determine_source_origin(source, attribution):

    source = normalise_publisher(source)

    if source in WIRE_SERVICES:
        return "wire_service_publisher"

    if source in CORPORATE_PUBLISHERS:
        return "corporate_source"

    if attribution:
        return "explicitly_attributed"

    return "unknown"


# ==================================================
# DUPLICATE DETECTION
# ==================================================

def token_similarity(a, b):

    tokens_a = set(a.split())
    tokens_b = set(b.split())

    if not tokens_a or not tokens_b:
        return 0

    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)

    jaccard = intersection / union

    sequence = SequenceMatcher(
        None,
        a,
        b
    ).ratio()

    return (
        jaccard * 0.65
    ) + (
        sequence * 0.35
    )


def compatible_articles(row_a, row_b):

    date_a = row_a["article_date"]
    date_b = row_b["article_date"]

    if date_a and date_b and date_a != date_b:
        return False

    assets_a = row_a["asset_set"]
    assets_b = row_b["asset_set"]

    if assets_a and assets_b and assets_a != assets_b:
        return False

    return True


def detect_duplicates(df):

    df = df.copy().reset_index(drop=True)

    df["normalised_title"] = df[
        "title"
    ].apply(normalise_title)

    df["headline_hash"] = df[
        "title"
    ].apply(headline_hash)

    if "published_at" in df.columns:

        df["article_date"] = df[
            "published_at"
        ].apply(extract_date)

    else:

        df["article_date"] = ""

    if "assets" in df.columns:

        df["asset_set"] = df[
            "assets"
        ].apply(extract_assets)

    else:

        df["asset_set"] = [
            frozenset()
            for _ in range(len(df))
        ]

    df["duplicate_group"] = "unique"
    df["duplicate_type"] = "unique"
    df["duplicate_confidence"] = "high"
    df["similarity_score"] = 1.0

    buckets = defaultdict(list)

    for index, row in df.iterrows():

        title = row["normalised_title"]

        if not title:
            continue

        key = (
            row["article_date"],
            tuple(sorted(row["asset_set"]))
        )

        buckets[key].append(index)

    parent = list(range(len(df)))

    def find(x):

        while parent[x] != x:

            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    def union(a, b):

        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:

            parent[root_b] = root_a

    pair_scores = {}

    for indices in buckets.values():

        if len(indices) < 2:
            continue

        for position, i in enumerate(indices):

            title_a = df.at[
                i,
                "normalised_title"
            ]

            for j in indices[position + 1:]:

                title_b = df.at[
                    j,
                    "normalised_title"
                ]

                if not compatible_articles(
                    df.loc[i],
                    df.loc[j]
                ):

                    continue

                if title_a == title_b:

                    score = 1.0

                else:

                    score = token_similarity(
                        title_a,
                        title_b
                    )

                if score >= SIMILARITY_THRESHOLD:

                    union(i, j)

                    pair_scores[(i, j)] = score

    components = defaultdict(list)

    for index in range(len(df)):

        components[find(index)].append(index)

    for members in components.values():

        if len(members) < 2:
            continue

        group_titles = sorted(
            df.at[i, "normalised_title"]
            for i in members
        )

        group_id = hashlib.sha1(
            "|".join(group_titles).encode("utf-8")
        ).hexdigest()[:10]

        publishers = set(
            normalise_publisher(
                df.at[i, "source_name"]
            )
            for i in members
        )

        exact = len(set(group_titles)) == 1

        if exact and len(publishers) > 1:

            duplicate_type = "possible_syndicated_copy"
            confidence = "medium"

        elif exact:

            duplicate_type = "exact_duplicate"
            confidence = "high"

        else:

            duplicate_type = "similar_headline"
            confidence = "low"

        scores = [
            score
            for (a, b), score in pair_scores.items()
            if a in members and b in members
        ]

        average_score = (
            sum(scores) / len(scores)
            if scores else 1.0
        )

        for index in members:

            df.at[
                index,
                "duplicate_group"
            ] = group_id

            df.at[
                index,
                "duplicate_type"
            ] = duplicate_type

            df.at[
                index,
                "duplicate_confidence"
            ] = confidence

            df.at[
                index,
                "similarity_score"
            ] = round(
                average_score,
                3
            )

    df["duplicate_count"] = df.groupby(
        "duplicate_group"
    )["title"].transform("count")

    return df.drop(
        columns=[
            "article_date",
            "asset_set"
        ]
    )


# ==================================================
# REPORTING
# ==================================================

def print_report(df):

    print("\n" + "=" * 60)
    print("       SOURCE INTELLIGENCE ENGINE V4")
    print("=" * 60)

    print("\nPublisher classification:")

    print(
        df["publisher_type"]
        .value_counts()
        .to_string()
    )

    print("\nPublisher classification confidence:")

    print(
        df["publisher_classification_confidence"]
        .value_counts()
        .to_string()
    )

    print("\nPublisher independence status:")

    print(
        df["publisher_independence_status"]
        .value_counts()
        .to_string()
    )

    print("\nSource origin classification:")

    print(
        df["source_origin"]
        .value_counts()
        .to_string()
    )

    print("\nDuplicate classification:")

    print(
        df["duplicate_type"]
        .value_counts()
        .to_string()
    )

    print("\nDuplicate confidence:")

    print(
        df["duplicate_confidence"]
        .value_counts()
        .to_string()
    )

    print("\nDuplicate groups:")

    print(
        df.loc[
            df["duplicate_count"] > 1,
            "duplicate_group"
        ].nunique()
    )

    print("\nAttributed origins:")

    attributed = df[
        df["attributed_origin"].notna()
        & (df["attributed_origin"] != "")
    ]

    if len(attributed):

        print(
            attributed["attributed_origin"]
            .value_counts()
            .to_string()
        )

    else:

        print("No explicit attribution detected.")

    print("\nUnclassified publishers:")

    unknown = df[
        df["publisher_type"]
        == "publisher_origin_unknown"
    ]

    if len(unknown):

        print(
            unknown["source_name"]
            .value_counts()
            .head(40)
            .to_string()
        )

    else:

        print("No unclassified publishers.")


# ==================================================
# MAIN
# ==================================================

def main():

    print("\n" + "=" * 60)
    print("          SOURCE INTELLIGENCE ENGINE V4")
    print("=" * 60)

    print("\n[1/5] Loading narrative articles...")

    df = pd.read_csv(INPUT_FILE)

    print("Articles loaded:", len(df))

    required = [
        "title",
        "source_name",
        "url",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    print("\n[2/5] Classifying publishers...")

    classifications = df[
        "source_name"
    ].apply(classify_publisher)

    df["publisher_type"] = classifications.apply(
        lambda result: result[0]
    )

    df["publisher_classification_confidence"] = classifications.apply(
        lambda result: result[1]
    )

    df["publisher_classification_basis"] = classifications.apply(
        lambda result: result[2]
    )

    df["publisher_independence_status"] = df[
        "publisher_type"
    ].apply(classify_independence)

    df["normalised_publisher"] = df[
        "source_name"
    ].apply(normalise_publisher)

    print("\n[3/5] Detecting attribution...")

    df["attributed_origin"] = df.apply(
        lambda row: detect_attribution(
            row["title"],
            row["source_name"]
        ),
        axis=1
    )

    df["source_origin"] = df.apply(
        lambda row: determine_source_origin(
            row["source_name"],
            row["attributed_origin"]
        ),
        axis=1
    )

    print("\n[4/5] Detecting duplicates...")

    df = detect_duplicates(df)

    print("\n[5/5] Saving intelligence report...")

    write_csv(df, OUTPUT_FILE)

    print_report(df)

    print("\nSaved:", OUTPUT_FILE)

    print("\nSOURCE INTELLIGENCE ENGINE V4 COMPLETED")


if __name__ == "__main__":
    main()

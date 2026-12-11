"""
signal_extract.py — genre detection, signal brief, custody breakdown, evidence shape.

Zero external dependencies. Drop alongside signal_sieve.py.
Imported by signal_sieve.analyze() when available (try/except import).

Phase 1.2 additions:
  detect_genre()          -> genre string
  build_custody_breakdown() -> layered custody dict
  build_evidence_shape()  -> evidence shape dict
  extract_signal_brief()  -> structured signal brief dict

Phase 1.6 additions:
  New genres: global_macro_market_update, investment_strategy_commentary
  _extract_macro_update()        -> macro weekly / global markets brief
  _extract_strategy_commentary() -> asset-manager allocation brief
  _detect_timeframe_mismatch()   -> early-session vs reported-performance check

Phase 1.7 additions:
  x_news_post                    -> breaking-news social post handling
  _extract_x_news_post()         -> receipt ladder for X/Twitter news posts
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Genre detection patterns
# ---------------------------------------------------------------------------

_FIN_TERMS = re.compile(
    r"\b(ticker|tickers|shares?|stocks?|ETFs?|NASDAQ|NYSE|TSX|CSE|OTC|"
    r"previous close|market session|basis points|trading volume|IPO|"
    r"market cap|breadth|rally|sell.?off|earnings|revenue|dividend|yield|"
    r"hedge fund|futures|options|portfolio|short interest|float|"
    r"sector|equit(?:y|ies)|index|indices)\b",
    re.I,
)
_FIN_NUMERIC = re.compile(
    r"(?<![A-Za-z])[A-Z]{2,5}(?!\w)\s*(?:/|-|—)\s*[A-Za-z]|"  # TICKER / Name
    r"\$\d+(?:\.\d+)?\b|"                                        # $0.53
    r"[-+]\d+(?:\.\d+)?%|"                                       # -3.5%
    r"\d+(?:\.\d+)?\s*bps\b",                                    # 25 bps
)
_PRESS_RELEASE = re.compile(
    r"\b(FOR IMMEDIATE RELEASE|press release|we are pleased to (?:announce|report|inform)|"
    r"the company (?:announces|is pleased)|(?:NASDAQ|NYSE|TSX|CSE):\s*[A-Z]+|"
    r"forward.?looking statements?|safe harbor|"
    r"for more information.{0,40}(?:contact|visit))\b",
    # NOTE: bare "investor relations" is intentionally excluded — too broad.
    # URL-based IR page detection is handled in detect_genre() via _PRIMARY_URL_HINTS.
    re.I,
)
# Phase 1.6 — financial genre sub-classification
_MACRO_INDICATORS = re.compile(
    r"\b(CPI|PPI|PCE|PMI|GDP|GNP|"
    r"inflation|deflation|"
    r"jobless claims|unemployment rate?|labor market|employment data|"
    r"retail sales|consumer spending|consumer confidence|"
    r"trade balance|trade surplus|trade deficit|current account|"
    r"monetary policy|yield curve|"
    r"fiscal policy|budget deficit|sovereign debt|"
    r"industrial production|manufacturing output)\b",
    re.I,
)
_MACRO_REGIONS = re.compile(
    r"\b(Europe|European|Eurozone|euro\s*zone|ECB|"
    r"Japan(?:ese)?|BoJ|Bank\s+of\s+Japan|Nikkei|"
    r"China|Chinese|PBOC|"
    r"emerging\s+markets?|EM\b|"
    r"UK|Britain|British|Bank\s+of\s+England|BoE|FTSE|"
    r"Canada|Bank\s+of\s+Canada|"
    r"Asia(?:n)?|Asia[- ]Pacific|APAC|"
    r"global\s+markets?|international\s+markets?)\b",
    re.I,
)
_ALLOCATION_TERMS = re.compile(
    r"\b(overweight|underweight|neutral\s+weight|"
    r"upgrad(?:e|es|ed|ing)|downgrad(?:e|es|ed|ing)|"
    r"tactical(?:ly)?|strategic(?:ally)?|"
    r"allocat(?:e|ion|ions|ed|ing)|portfolio\s+weight|"
    r"house\s+view|asset\s+class(?:es)?|"
    r"risk[- ]on|risk[- ]off|conviction|"
    r"rebalanc(?:e|ing)|positioning)\b",
    re.I,
)
_FORWARD_LOOKING = re.compile(
    r"\b(we\s+(?:expect|believe|project|forecast|anticipate|prefer)|"
    r"our\s+(?:view|outlook|expectation|target|forecast)|"
    r"projected?|forecastin?g?|expected?\s+to|"
    r"in\s+our\s+(?:view|opinion|assessment)|"
    r"we\s+(?:are\s+positioning|remain\s+(?:cautious|constructive|bullish|bearish))|"
    r"medium[- ]term\s+(?:view|outlook)|"
    r"12[- ]month\s+(?:view|target|return))\b",
    re.I,
)
# Attribution verb for macro/strategy extractors
_ATTRIB_VERB = re.compile(
    r"\b(said|stated|noted|told|wrote|added|confirmed|indicated|announced|signaled)\b",
    re.I,
)

_OPINION_HINTS = re.compile(
    r"\b(in my (?:view|opinion)|i (?:believe|think|argue|contend)|my take|our take|"
    r"the (?:real|true|actual) (?:issue|problem|story)|"
    r"what (?:nobody|everyone)|we should|they should|"
    r"the fact is|let me be clear|make no mistake|in my judgment)\b",
    re.I,
)
_SOCIAL_HINTS = re.compile(
    r"(?:^|\s)(?:RT\s+@|#[A-Za-z]\w{1,}|@[A-Za-z]\w{1,}|\bthread\b|\bdm me\b|\bfollow\b)",
    re.I | re.MULTILINE,
)
# Strong post markers: the structural evidence that a text IS a post, not
# merely a text mentioning a platform. @handles, #tags, and RT @ forms
# are post format; bare "follow"/"thread" words are ordinary prose.
_STRONG_POST_MARKERS = re.compile(
    r"(?:^|\s)(?:RT\s+@|#[A-Za-z]\w{1,}|@[A-Za-z]\w{1,})",
    re.I | re.MULTILINE,
)
_X_NEWS_CUES = re.compile(
    r"\b(breaking|developing|just\s+in|update|confirmed|unconfirmed|"
    r"reports?|sources?|eyewitness|scanner|statement|press\s+conference|"
    r"police|fire|officials?|agency|Reuters|AP|AFP|BBC|CNN|local\s+media)\b",
    re.I,
)
_X_HOST_RE = re.compile(r"\b(?:x\.com|twitter\.com|mobile\.twitter\.com)\b", re.I)
_REGULATORY_URL = re.compile(
    r"\b(sec\.gov|sedarplus\.ca|sedar\.com|cftc\.gov|finra\.org|edgar)\b",
    re.I,
)
_PRIMARY_URL_HINTS = (
    "sec.gov", "sedarplus", "sedar.com", "edgar",
    "investor.", "/investors/", "/ir/",
    "press-release", "press_release", "news-release", "newswire",
    ".csv", ".json", "arxiv.org", "pubmed", "doi.org", "clinicaltrials.gov",
)
_NEWSLIKE_URL_HINTS = (
    "news", "article", "story", "blog", "substack", "medium.com",
    "forbes.com", "reuters.com", "apnews.com", "bloomberg.com",
    "cnbc.com", "marketwatch.com", "thestreet.com", "benzinga.com",
    "seekingalpha.com", "motleyfool.com", "markets", "finance",
)


# Explicit opinion/take markers (RC11, E1): "Our take" / "my take" /
# "in my view" mark an analysis piece, and must push AWAY from
# official_release — a secondary analysis piece with an explicit
# "Our take" section is not the vendor's release, however often it
# mentions the press release.
_OPINION_STRONG_RE = re.compile(
    r"\b(?:our take|my take|in my (?:view|opinion)|our view)\b", re.I)


def detect_genre(text: str, url: str = "") -> str:
    """Classify article genre.

    Returns one of:
      regulatory_filing | official_release | release_artifact |
      investment_strategy_commentary | global_macro_market_update |
      financial_market_snapshot |
      x_news_post |
      news_article | opinion_article | social_post | generic_article
    """
    lower_url = url.lower()

    is_x_url = bool(_X_HOST_RE.search(lower_url))
    if is_x_url and (_X_NEWS_CUES.search(text) or "/status/" in lower_url):
        return "x_news_post"

    # RC11 (E1): model-card / release-artifact genre — a Hugging
    # Face model card, an arXiv abstract, or a technical report is a
    # release artifact, not a generic article (run-30: the HF card
    # read as generic_article; same class as Nov 17's arXiv
    # abstract). The URL is the doc's own location, not a link in
    # the text, so a hosted card/abstract is identified by it; the
    # text shape covers a tech report fed without its URL (title
    # zone names it a technical report and it carries an abstract).
    if "huggingface.co" in lower_url or "arxiv.org" in lower_url:
        return "release_artifact"
    if ("technical report" in text[:300].lower()
            and "abstract" in text[:1500].lower()):
        return "release_artifact"

    if _REGULATORY_URL.search(lower_url):
        return "regulatory_filing"

    has_strong_opinion = bool(_OPINION_STRONG_RE.search(text))
    if any(h in lower_url for h in (
        "investor.", "/investors/", "/ir/",
        "newswire", "press-release", "press_release", "news-release",
    )) and not has_strong_opinion:
        return "official_release"

    # Require at least 2 distinct press-release signals to avoid false positives
    # when text merely *mentions* a press release in passing.
    if len(_PRESS_RELEASE.findall(text)) >= 2 and not has_strong_opinion:
        return "official_release"

    fin_terms = _FIN_TERMS.findall(text)
    fin_term_hits = len(fin_terms)
    fin_num_hits  = len(_FIN_NUMERIC.findall(text))
    # Gaps build 2026-12-10 (run-40 genre): genuine market
    # vocabulary, for the investment-strategy gate below and the
    # snapshot fallback after it — the same distinct-terms rule the
    # snapshot fallback already uses (excluding "index"/"indices"/
    # "options", which are false friends in model-release prose).
    market_terms = {t.lower() for t in fin_terms
                    if t.lower() not in ("index", "indices", "options")}

    # Phase 1.6: financial genre sub-classification
    # Check allocation-heavy text first (investment strategy) — must come before
    # the generic financial_market_snapshot fallback so BlackRock-style
    # commentary isn't mis-classified as a brokerage snapshot.
    # Gaps build 2026-12-10 (run-40 genre): the branch used to fire
    # on dollar amounts alone — a pricing analysis with zero
    # financial terms ($0.034, $0.2016 product prices) and three
    # "upgrade" hits (a product-feature upgrade, not an analyst
    # upgrade) read as investment_strategy_commentary. It now
    # requires >= 2 DISTINCT genuine market terms, so $ amounts
    # plus a product word can no longer mint a strategy genre.
    if (fin_term_hits >= 2 or fin_num_hits >= 2):
        alloc_hits  = len(_ALLOCATION_TERMS.findall(text))
        if alloc_hits >= 3 and len(market_terms) >= 2:
            return "investment_strategy_commentary"

        macro_hits  = len(_MACRO_INDICATORS.findall(text))
        region_hits = len(_MACRO_REGIONS.findall(text))
        if macro_hits >= 3 and region_hits >= 2:
            return "global_macro_market_update"

    # If the text is financially worded but not a snapshot or macro
    # piece, call it a snapshot — narrow by construction: an
    # "earnings snapshot" is not about the market at large.
    # v1.8.5 (Nov 6): this fallback requires financial vocabulary
    # breadth, not repetition of one ambiguous word. A model-release
    # announcement whose only financial term is "index" (Intelligence
    # Index, AA Index, index version, per index task — all
    # benchmark-index mentions) is not a market snapshot, whatever its
    # $ amounts and ticker-shaped benchmark names say. A genuine
    # snapshot names tickers, shares, breadth, sectors, OTC, investors.
    # RC11 (E1, runs 28-29): "options" is the same kind of false
    # friend — a model-release article's "deployment options" /
    # "model options" is not market content — and one distinct
    # market word is not breadth. A snapshot needs at least two
    # distinct market terms beyond "index"/"options" (prices,
    # tickers, market moves), not just repetition.
    # Gaps build 2026-12-10 (run-40 genre): market_terms is computed
    # once above and shared with the investment-strategy gate.
    snapshot_terms = market_terms
    if fin_term_hits >= 4 and fin_num_hits >= 3 and len(snapshot_terms) >= 2:
        return "financial_market_snapshot"

    if any(h in lower_url for h in _NEWSLIKE_URL_HINTS):
        return "news_article"

    # Text-only social classification requires POST STRUCTURE (Arch review
    # 2026-11-04): a short text carrying strong post markers (@handle,
    # #tag, RT @). Mentioning a platform — "follow standardized
    # instructions" inside a 2,000-char analysis — is not evidence the
    # document belongs to that platform, so bare "follow"/"thread" words
    # in longer text fall through to the opinion/generic checks below.
    if _SOCIAL_HINTS.search(text):
        if _STRONG_POST_MARKERS.search(text) and len(text) <= 2000:
            if _X_NEWS_CUES.search(text):
                return "x_news_post"
            return "social_post"

    if _OPINION_HINTS.search(text):
        return "opinion_article"

    return "generic_article"


# ---------------------------------------------------------------------------
# Named source detection — split into data providers vs market venues
# ---------------------------------------------------------------------------

# Data providers / research services / government statistics agencies
# v1.8.8, Fix 2: "SEC" never matches inside a benchmark name —
# "SEC-bench" / "SEC Bench" / "SECbench" is a benchmark, not the US
# Securities and Exchange Commission. A bare "SEC" (SEC filings, the
# SEC) still matches.
_DATA_PROVIDER_RE = re.compile(
    r"\b(Finnhub|Bloomberg|Reuters|FactSet|Refinitiv|S&P Global|S&P 500|"
    r"Moody'?s|Fitch|EDGAR|SEC(?![-\s]?[Bb]ench)|SEDAR|"
    r"Yahoo Finance|Google Finance|Morningstar|CapIQ|PitchBook|Crunchbase|"
    r"CoinMarketCap|CoinGecko|Glassnode|Dune Analytics|"
    r"Alpha Vantage|Quandl|FRED|World Bank|IMF|BLS|BEA|Census Bureau|"
    r"Federal Reserve|The Fed)\b",
)

# Market venues / exchanges / trading platforms
_MARKET_VENUE_RE = re.compile(
    r"\b(NASDAQ|NYSE|TSX|CSE|OTC(?:\s+Markets)?|LSE|ASX|HKEX|SGX|Euronext|"
    r"CBOE|CME|NYMEX|ICE|Cboe)\b",
)

# Combined — keeps backward-compat for code that calls _find_named_sources()
# (Same SEC-bench exclusion as _DATA_PROVIDER_RE above.)
_DATA_SOURCES = re.compile(
    r"\b(Finnhub|Bloomberg|Reuters|FactSet|Refinitiv|S&P Global|S&P 500|"
    r"Moody'?s|Fitch|EDGAR|SEC(?![-\s]?[Bb]ench)|SEDAR|NYSE|NASDAQ|TSX|CSE|OTC(?:\s+Markets)?|"
    r"Yahoo Finance|Google Finance|Morningstar|CapIQ|PitchBook|Crunchbase|"
    r"CoinMarketCap|CoinGecko|Glassnode|Dune Analytics|"
    r"Alpha Vantage|Quandl|FRED|World Bank|IMF|BLS|BEA|Census Bureau|"
    r"Federal Reserve|The Fed|LSE|ASX|HKEX|SGX|Euronext|CBOE|CME|NYMEX|ICE)\b",
)


def _unique_ordered(hits: List[str]) -> List[str]:
    seen: set = set()
    out: List[str] = []
    for h in hits:
        if h.lower() not in seen:
            seen.add(h.lower())
            out.append(h)
    return out


def _find_named_sources(text: str) -> List[str]:
    """All named data sources and market venues (combined)."""
    return _unique_ordered(_DATA_SOURCES.findall(text))


def _find_data_providers(text: str) -> List[str]:
    """Data providers / research services / government agencies only."""
    return _unique_ordered(_DATA_PROVIDER_RE.findall(text))


def _find_market_venues(text: str) -> List[str]:
    """Market exchanges and trading venues only."""
    return _unique_ordered(_MARKET_VENUE_RE.findall(text))


# ---------------------------------------------------------------------------
# Bullet compression
# ---------------------------------------------------------------------------

def _normalize_table_row(sent: str) -> str:
    """Render a markdown table row as a structured claim instead of
    raw pipe text (RC11, B2): "| Activated parameters per token |
    25B |" becomes "Activated parameters per token: 25B". A row is
    only normalized when it starts and ends with a pipe and carries
    at least two cells; a stray pipe mid-sentence is untouched."""
    s = sent.strip()
    if s.startswith("|") and s.endswith("|") and s.count("|") >= 3:
        cells = [c.strip() for c in s.strip("|").split("|")]
        cells = [c for c in cells if c]
        if len(cells) >= 2:
            return f"{cells[0]}: {', '.join(cells[1:])}"
    return s


def _compress(text: str, max_chars: int = 200) -> str:
    """Truncate bullet text to max_chars at a word boundary.

    Strips dangling open punctuation (unclosed parentheses, brackets, etc.)
    so cut-off items don't look like 'Company (TICK…'.
    """
    text = _normalize_table_row(text.strip())
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > max_chars // 2:
        truncated = truncated[:last_space]
    # Strip trailing noise: punctuation, open brackets, partial words
    truncated = re.sub(r"[\s.,;:\-–—(\[{]+$", "", truncated)
    return truncated + "…"


# ---------------------------------------------------------------------------
# TOP MOVERS parsing
# ---------------------------------------------------------------------------

_TOP_MOVER_ROW = re.compile(
    r"\b([A-Z]{2,5})\b"           # ticker
    r"(?:[^\n.!?]{0,40})"         # optional label / company name snippet
    r"(?:C?\$\s*\d+(?:\.\d+)?)"   # price
    r"[^\n.!?]{0,40}"             # gap
    r"([-+]\d+(?:\.\d+)?%)",      # change
)

# Known words that look like tickers but aren't
_FAKE_TICKERS = frozenset({
    "OTC", "THE", "FOR", "AND", "NOT", "ARE", "HAS", "HAD", "WAS", "ITS",
    "ALL", "BUT", "CAN", "DID", "GET", "GOT", "LET", "MAY", "NEW", "NOW",
    "OUT", "OWN", "PUT", "RUN", "SAY", "SET", "USE", "WAY", "WHO", "WHY",
    "YET", "YOU", "CMS", "SEC", "FDA", "TSX", "CSE", "ETF", "IPO", "CEO",
    "CFO", "COO", "CBD", "THC", "CEO", "EBITDA",
})


_PRICE_RE   = re.compile(r"C?\$\s*\d+(?:\.\d+)?")
_CHANGE_RE  = re.compile(r"[-+]\d+(?:\.\d+)?%")
_COMPANY_BEFORE_RE = re.compile(
    r"([A-Za-z][A-Za-z\s&',.\-]{2,35})\s*\(\s*$"
)


def _parse_top_movers(text: str) -> List[str]:
    """Extract ticker / price / change rows from market snapshot text.

    Returns a list of compact display strings like:
      'VFF  $2.53  +1.20%  (Village Farms International)'
    Handles the common 'CompanyName (TICKER) at $price (±change%)' pattern
    and strips stray closing parentheses that follow the ticker.
    """
    results: List[str] = []
    seen: set = set()

    for m in _TOP_MOVER_ROW.finditer(text):
        ticker = m.group(1)
        if ticker in _FAKE_TICKERS or ticker in seen:
            continue
        seen.add(ticker)

        span = m.group(0)
        price_m  = _PRICE_RE.search(span)
        change_m = _CHANGE_RE.search(span)
        if not price_m or not change_m:
            continue

        price  = price_m.group(0).replace(" ", "")
        change = change_m.group(0)

        # Look back up to 50 chars for a "CompanyName (" pattern
        ctx_start = max(0, m.start() - 50)
        ctx = text[ctx_start: m.start()]
        comp_m = _COMPANY_BEFORE_RE.search(ctx)
        company = comp_m.group(1).strip() if comp_m else ""

        if company:
            display = f"{ticker}  {price}  {change}  ({company})"
        else:
            display = f"{ticker}  {price}  {change}"

        results.append(display)

    return results[:12]


# ---------------------------------------------------------------------------
# Custody breakdown
# ---------------------------------------------------------------------------

_PUBLISHER_WEIGHTS: Dict[str, float] = {
    "primary": 0.88,
    "regulatory_filing": 0.92,
    "official": 0.78,
    "official_release": 0.78,
    "expert": 0.72,
    "first_hand": 0.84,
    "secondary": 0.65,
    "secondary_market_article": 0.65,
    "global_macro_market_update": 0.65,   # Phase 1.6
    "investment_strategy_commentary": 0.68,  # Phase 1.6 — institutional, slightly above secondary
    "news_article": 0.65,
    "tertiary": 0.42,
    "anonymous": 0.28,
    "social": 0.28,
    "social_post": 0.28,
    "opinion": 0.40,
    "opinion_article": 0.40,
    "unknown": 0.25,
    "generic_article": 0.50,
}


def build_custody_breakdown(
    text: str,
    genre: str,
    source_type: str,
    source_url: str,
    st_confidence: float,
    hosted_first_party: bool = False,
    hosted_reason: str = "",
    hosted_candidate: bool = False,
    hosted_namespace_matched: bool = False,
    hosted_ownership_status: str = "none",
    hosted_ownership_reason: str = "",
    source_url_provenance: str = "none",
    claimed_publisher_org: str = "",
    claimed_publisher_org_reason: str = "",
    feed_declared_publisher: str = "",
    organizations_mentioned: Optional[List[str]] = None,
    byline: Optional[str] = None,
    hosting_namespace: str = "",
    speaks_as_originator: bool = False,
) -> Dict:
    """Return layered custody breakdown.

    primary_source_present is True when a primary link is present in
    the text OR the document itself is a hosted first-party artifact
    (v1.8.1, gap 1): a vendor's own release artifact hosted on a
    third-party page IS the primary source material, not merely a
    document that links to one.

    v1.8.2 (Arch objection 2026-11-05): candidate and ownership are
    separate questions. `hosted_artifact_candidate` says whether the
    document behaves like a first-party release artifact, while
    `hosted_ownership_status` ("verified" | "candidate_uncertain" |
    "none") says whether ownership was independently established by
    hosting context. A candidate whose ownership is not established is
    NEVER primary_source_present: it is a candidate primary with
    uncertain ownership, not a verified primary.

    v1.8.3 (Arch notes 2026-11-06): namespace matching is recorded
    as its own fact (`hosted_namespace_matched`), independent of
    ownership. A namespace match is stronger than a bare claim but
    is NOT ownership verification: no trusted verification mechanism
    exists in this system (no verified-org registry; source URLs are
    caller-supplied with no authenticated retrieval record), so
    `hosted_ownership_status` is "verified" only through a future
    trusted channel. `source_url_provenance` records where the URL
    came from — "caller_supplied" whenever one was given, "none"
    otherwise — so a namespace match on a caller-supplied URL can
    never silently pose as authenticated retrieval evidence.

    v1.8.6, P1/P3 (Arch plan 2026-11-08): the custody fields are
    separated so they can be read without forcing agreement.
    `claimed_publisher_org` is the org the document itself names
    (feed header first, then authorship constructions) — a claim,
    never a verification. `hosting_namespace` is where the document
    is hosted (artifact host's first path segment, else the
    registrable-domain label) — a location fact, not an identity.
    `independently_verified_owner` is the claimed org only when
    ownership was independently established through a trusted
    channel, else None; no trusted channel exists today, so it is
    None for every document. `custody_field_notes` documents what
    each field measures, so a reader can see why two fields disagree
    instead of the system papering over the disagreement.

    v1.8.7, B2: `primary_origin_status` ("verified" | "claimed" |
    "none") derives the origin-authentication state from the existing
    inputs, and `speaks_as_originator` records whether the document
    speaks in the originator's own voice (passed through from the
    caller's voice check; a wording fact, not a custody verdict).

    v1.8.8, Fix 2: source identities are separate fields, never
    merged into one guessed publisher. `claimed_publisher_org` is
    the feed-declared publisher (caller source_name) first, then the
    feed header in the text, else None — a word found in the body
    never becomes the claimed publisher. `claimed_publisher_org_reason`
    says which of those three produced it. `feed_declared_publisher`
    is the caller-declared publisher on its own. `organizations_mentioned`
    lists every org the body's authorship constructions name (mentioned,
    not claimed). `byline` is the individual "by X" in the byline zone,
    or None.
    """
    data_providers = _find_data_providers(text)
    market_venues  = _find_market_venues(text)
    named_srcs     = _unique_ordered(data_providers + market_venues)
    primary_linked = bool(re.search(
        r"https?://(?:sec\.gov|sedarplus|sedar\.com|edgar|doi\.org|arxiv\.org|pubmed)",
        text.lower(),
    ))
    attribution_hits = len(re.findall(
        r"\b(said|reported|according to|stated|confirmed|per|found|cited)\b",
        text, re.I,
    ))
    publisher_custody = _PUBLISHER_WEIGHTS.get(source_type, 0.40)
    data_custody = 0.85 if primary_linked else (0.60 if data_providers else 0.30)
    claim_custody = min(0.30 + attribution_hits * 0.07, 0.85)
    # v1.8.6, P1/P3: the verified owner is the claimed org only when
    # ownership was independently established; otherwise None. No
    # trusted channel exists today, so this is None for every
    # document — that is the honest state, not a gap to fill by
    # re-describing a namespace match.
    # v1.8.7, B2: origin status, derived from the existing inputs only.
    # "verified" — ownership independently established (a verified
    # hosted first-party artifact); "claimed" — the document (or its
    # feed) claims primary origin without independent authentication:
    # a hosted candidate, a primary link in the text, a claimed
    # publisher org, or originator voice; "none" — no origin claim at
    # all. A claimed origin is never verified on the document's own
    # say-so.
    if hosted_ownership_status == "verified" or hosted_first_party:
        primary_origin_status = "verified"
    elif hosted_candidate or primary_linked or claimed_publisher_org or speaks_as_originator:
        primary_origin_status = "claimed"
    else:
        primary_origin_status = "none"
    independently_verified_owner = (
        claimed_publisher_org if hosted_ownership_status == "verified" else None
    )
    return {
        "publisher_custody":      round(publisher_custody, 2),
        "data_custody":           round(data_custody, 2),
        "claim_custody":          round(claim_custody, 2),
        "source_type_confidence": round(st_confidence, 2),
        "primary_source_present": primary_linked or hosted_first_party,
        "primary_source_linked":  primary_linked,
        "hosted_first_party_artifact": hosted_first_party,
        "hosted_first_party_reason":   hosted_reason,
        "hosted_artifact_candidate":   hosted_candidate,
        "hosted_namespace_matched":   hosted_namespace_matched,
        "hosted_ownership_status":     hosted_ownership_status,
        "hosted_ownership_reason":     hosted_ownership_reason,
        "source_url_provenance":       source_url_provenance,
        "claimed_publisher_org":       claimed_publisher_org or None,
        "claimed_publisher_org_reason": claimed_publisher_org_reason or None,
        "feed_declared_publisher":     feed_declared_publisher or None,
        "organizations_mentioned":     organizations_mentioned or [],
        "byline":                      byline,
        "hosting_namespace":           hosting_namespace or None,
        "independently_verified_owner": independently_verified_owner,
        "primary_origin_status":        primary_origin_status,
        "speaks_as_originator":         speaks_as_originator,
        "custody_field_notes": {
            "custody_label": (
                "Text-form + declared-type proximity: what the document "
                "looks like, and how close its declared type sits to "
                "that form. It does not certify who published it."
            ),
            "primary_source_present": (
                "Verified first-party presence only: a linked primary "
                "source, or a hosted artifact whose ownership was "
                "independently established. A candidate with uncertain "
                "ownership is never present."
            ),
            "source_type_confidence": (
                "Declared-vs-inferred agreement: how far the inferred "
                "source type agrees with the declared one. Low "
                "confidence means the declaration and the text "
                "disagree, not that the text is false."
            ),
            "claim_custody": (
                "Attribution density: how often the text attributes "
                "claims to a named source (said/reported/according "
                "to/...). A density measure, not a verification of any "
                "single attribution."
            ),
            "publisher_custody": (
                "A weight for the effective source type: how much "
                "custody that type of document usually carries. A "
                "prior, not a measurement of this document."
            ),
            "claimed_publisher_org": (
                "The org the feed declares as publisher: the "
                "caller-declared source_name first, then the feed "
                "header in the text, else None. A word found in the "
                "body never becomes the claimed publisher. A claim, "
                "never a verification."
            ),
            "claimed_publisher_org_reason": (
                "Which declaration produced the claimed publisher "
                "org: feed-declared publisher (source name), feed "
                "header in text, or no publisher declared in feed "
                "header or source name."
            ),
            "feed_declared_publisher": (
                "The publisher the caller declared in source_name "
                "(<Publisher> — <Title>), on its own — the feed's "
                "declaration, not a verification."
            ),
            "organizations_mentioned": (
                "Every org the body's authorship constructions name, "
                "in first-mention order. Mentioned, not claimed: a "
                "body mention is never the publisher."
            ),
            "byline": (
                "The individual byline ('by X') when one sits in the "
                "byline zone (the first ~600 chars), as written; None "
                "otherwise. A person's name, not an org."
            ),
            "hosting_namespace": (
                "Where the document is hosted: the artifact host's "
                "first path segment, or the registrable-domain label "
                "of the source URL's host. A location fact, not an "
                "identity."
            ),
            "independently_verified_owner": (
                "The claimed org, only when ownership was "
                "independently established through a trusted channel; "
                "None otherwise. No trusted channel exists in this "
                "system today, so this is None for every document."
            ),
            "primary_origin_status": (
                "Whether the document's origin as a primary source is "
                "independently authenticated ('verified'), merely "
                "claimed by the document or its feed ('claimed'), or "
                "not claimed at all ('none'). A claimed origin is "
                "never verified on the document's own say-so."
            ),
            "speaks_as_originator": (
                "Whether the document speaks in the originator's own "
                "voice (a first-party announcement or first-person "
                "research conduct), without the secondary-reporting "
                "veto. A wording fact, not a custody verdict."
            ),
        },
        "data_source_named":      bool(data_providers),
        "data_source_name":       data_providers[0] if data_providers else None,
        "named_data_providers":   data_providers,
        "markets_venues_mentioned": market_venues,
    }


# ---------------------------------------------------------------------------
# Evidence shape
# ---------------------------------------------------------------------------

_INTERP_CUES = re.compile(
    r"\b(tone|constructive|cautious|investors? appear|suggests?|signals?|"
    r"could|may indicate|likely|pressure|momentum|optimis\w*|sentiment|"
    r"poised|positioned|seems|appears? to|heading|trending|"
    r"outperform|underperform|bullish|bearish)\b",
    re.I,
)
_CAVEAT_CUES = re.compile(
    r"\b(reflects? prior|not live|as of|OTC price|prior (?:close|trading)|"
    r"no filing|no announcement|data provided by|source:|caveat|"
    r"note:|disclaimer|subject to change|may be delayed|estimated|approximate|"
    r"for informational purposes)\b",
    re.I,
)
# v1.8.10b (RC10b, run-26 gap 8): the bare "via " cue is gone from
# _CAVEAT_CUES. It was meant to catch sourcing language, but "via" is
# an ordinary preposition and the cue fired on plain mechanism —
# "27.3% flags captured via intended exploits", "via Cerebras",
# "via the API" — so a primary's own headline sentence was classified
# as a source_caveat and never reached the key-signal check. Sourcing
# is still caught by "source:", "data provided by", "as of",
# "estimated", "subject to change", and the other cues in the regex.
_MISSING_CUES = re.compile(
    r"\b(no filing|no announcement|cause is unknown|no (?:clear )?driver|"
    r"not identified|unconfirmed|unverified|cannot confirm|unclear why|"
    r"reason for the \w+ (?:move|drop|jump|spike|decline|rally))\b",
    re.I,
)


def build_evidence_shape(
    text: str,
    sentences: List[str],
    anchored: int,
    unanchored: int,
) -> Dict:
    """Return evidence shape dict."""
    num_hits = len(re.findall(
        r"\$\d+(?:\.\d+)?|\b\d+(?:\.\d+)?(?:\s*(?:%|bps|million|billion|M\b|B\b|K\b))",
        text,
    ))
    local_numeric = "high" if num_hits >= 10 else ("medium" if num_hits >= 4 else "low")

    primary_links = bool(re.search(
        r"https?://(?:sec\.gov|sedarplus|edgar|doi\.org|arxiv\.org|pubmed)",
        text.lower(),
    ))
    all_links = len(re.findall(r"https?://\S+", text))
    external_receipts = (
        "strong" if primary_links else
        "medium" if all_links >= 2 else
        "weak"   if all_links >= 1 else
        "none"
    )

    data_providers = _find_data_providers(text)
    market_venues  = _find_market_venues(text)
    named_srcs     = _unique_ordered(data_providers + market_venues)
    interp_count   = len(_INTERP_CUES.findall(text))
    missing_count  = len(_MISSING_CUES.findall(text))

    return {
        "local_numeric_anchors":      local_numeric,
        "named_sources":              named_srcs,         # kept for backward compat
        "named_data_providers":       data_providers,
        "markets_venues_mentioned":   market_venues,
        "external_receipts":          external_receipts,
        "primary_links_present":      primary_links,
        "source_caveats_present":     bool(_CAVEAT_CUES.search(text)),
        "unverified_claims_count":    missing_count,
        "interpretive_claims_count":  interp_count,
    }


# ---------------------------------------------------------------------------
# Signal brief extraction
# ---------------------------------------------------------------------------

_TICKER_PRICE_PAT = re.compile(
    r"\b[A-Z]{2,5}\b[^.!?\n]{0,80}(?:\$\d+(?:\.\d+)?|[-+]\d+(?:\.\d+)?%)",
)
_BREADTH_PAT = re.compile(
    r"\b\d+\s*(?:stocks?|tickers?|names?|issues?)?\s*(?:up|down|advanc\w*|declin\w*|flat|unchanged)\b",
    re.I,
)
_SESSION_PAT = re.compile(
    r"\b(?:\d{1,2}:\d{2}\s*(?:am|pm|ET|EST|PT|UTC)|today|this morning|"
    r"this session|as of (?:this )?\w+|market open|market close|"
    r"premarket|at open|at close|Wednesday|Monday|Tuesday|Thursday|Friday)\b",
    re.I,
)


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _is_table_grid_row(sent: str) -> bool:
    """True when a sentence is a table row carrying a measurement —
    a markdown pipe row with a value cell, or a "Label: v1, v2, ..."
    grid row of bare numbers (RC11, B1: headline numbers live in
    tables, and a bare "88.82" with no unit is still a benchmark
    score when its row says so). A header row never qualifies: it
    has no value cell ("| Benchmark | GigaChat 4 |" — "GigaChat 4"
    is a name, not a value), and a prose sentence with a few
    numbers stays prose (numeric share must clear half with at
    least two numbers)."""
    s = sent.strip()
    if s.startswith("|") and s.endswith("|"):
        cells = [c.strip() for c in s.strip("|").split("|")]
        cells = [c for c in cells if c]
        if len(cells) < 2:
            return False
        return any(re.fullmatch(
            r"\$?\d+(?:\.\d+)?\s*(?:%|bps|million|billion|thousand|[BMKT])?",
            c.strip("().")) for c in cells)
    if ":" in s:
        label, _, rest = s.partition(":")
        if 2 <= len(label.strip()) <= 80 and rest.strip():
            toks = re.findall(r"[^\s,;]+", rest)
            # RC11 (B1, run-29): a sentence-final value carries its
            # period ("66.3 vs 60.1.") — strip it before matching,
            # or the last number in every grid row is invisible.
            nums = [t for t in toks
                    if re.fullmatch(r"\d+(?:\.\d+)?(?:%|[BMKT])?",
                                    t.strip("()."))]
            return len(nums) >= 2 and len(nums) >= len(toks) / 2
    return False


# A number quoted from the source, with a metric cue nearby (RC11,
# B1): a quoted span is where headline numbers hide in announcement
# posts ("... decision index 2.1. (76.4)"), and a bare decimal in
# quotes is a score when the sentence names the metric.
_QUOTED_NUMBER_RE = re.compile(
    r'"[^"\n]{0,200}\d+(?:\.\d+)?[^"\n]{0,200}"'
    r"|“[^”\n]{0,200}\d+(?:\.\d+)?[^”\n]{0,200}”")
# RC11 (B1): the cue is what makes a bare decimal specific — verb
# forms ("scored", "leads", "posts"), superlatives ("highest",
# "weakest", "best"), and plurals ("benchmarks", "scores") all
# name the metric just as well as the singular nouns do.
_METRIC_CUE_RE = re.compile(
    r"\b(?:index|indices|scores?|scored|benchmarks?|rank(?:s|ed|ing)?"
    r"|decision|leads?|leading|posts?|posted|ties?|tied|tops?"
    r"|highest|lowest|best|worst|strongest|weakest|claims?|claimed"
    r"|first|second|third|#\d)\b",
    re.I)
# A bare decimal standing on its own (RC11, B1): not a version
# number ("v2.1" is excluded by the lookbehind — "v" is a word
# character) and not part of a longer dotted token ("76.4.5" is a
# version, not a score). A sentence-final period does NOT end the
# number: "Both models scored 76.4." must match, so the lookahead
# bars a following word character or a period-plus-digit, not a
# bare period.
_BARE_DECIMAL_RE = re.compile(r"(?<![\w.])\d+\.\d+(?![\w])(?!\.\d)")


def _is_key_signal_generic(sent: str) -> bool:
    """Sentence has specific numeric data and some attribution/specificity.

    Magnitude suffixes (M/B/K/T) count as units — "280B total
    parameters", "33.5T tokens" are numeric data (Arch review
    2026-11-05, v1.8.1: the Nov 5 model card carried no key signals
    at all because bare magnitudes were invisible to this pattern).
    Bare decimals without any unit ("93.3") still do not qualify on
    their own: a bare number with no magnitude is not specific enough
    to be a signal — unless the sentence names the metric (RC11,
    B1): "Both models scored 76.4", "79.55 on BFCL v4 leads its
    row", "65.72, the highest figure in that row" are scores, not
    stray numbers, because a metric cue anchors them.
    Gaps build 2026-12-10 (run-41 gap: dev.to 0 key signals):
    the spelled-out forms of units already recognised were
    invisible — "50 percent faster" (not "50%") and "100 trillion
    tokens" (trillion was missing from the magnitude list) left
    the doc's one attributed numeric sentence unminted. "percent"
    is the same unit as "%", "trillion" the same magnitude class
    as billion — no new number class is admitted, and bare
    integers ("200 foundation models", "December 9") still do
    not qualify: a bare count with no unit or metric cue is not
    specific enough to be a signal.
    """
    has_number = bool(re.search(
        r"\$\d+|\b\d+(?:\.\d+)?(?:\s*(?:%|percent|million|billion|trillion|thousand|bps|M\b|B\b|K\b|T\b))",
        sent, re.I,
    ))
    has_attr = bool(re.search(
        r"\b(?:said|reported|found|shows?|data|according to|per|filed|published|recorded)\b",
        sent, re.I,
    ))
    if has_number and (has_attr or len(sent.split()) >= 12):
        return True
    # RC11 (B1): table rows and quoted spans mint as signals even
    # with bare decimals — the row or the quote supplies the context
    # the bare number lacks on its own.
    if _is_table_grid_row(sent):
        return True
    if _QUOTED_NUMBER_RE.search(sent) and _METRIC_CUE_RE.search(sent):
        return True
    # RC11 (B1): an unquoted bare decimal with a metric cue mints
    # too — the cue, not the quote, is what makes it specific.
    if _BARE_DECIMAL_RE.search(sent) and _METRIC_CUE_RE.search(sent):
        return True
    return False


def _extract_financial(text: str, source_type: str, source_url: str) -> Dict:
    sentences      = _split_sentences(text)
    data_providers = _find_data_providers(text)
    market_venues  = _find_market_venues(text)
    named_srcs     = _unique_ordered(data_providers + market_venues)
    primary_linked = bool(re.search(
        r"https?://(?:sec\.gov|sedarplus|edgar|doi\.org|arxiv)", text.lower(),
    ))

    # ── Extract TOP MOVERS table rows first ──────────────────────────────────
    top_movers = _parse_top_movers(text)
    # Build a set of ticker strings to skip during sentence classification
    _mover_tickers = {m.split()[0] for m in top_movers if m}

    key_signals: List[str] = []
    source_caveats: List[str] = []
    interpretation: List[str] = []
    missing_receipts: List[str] = []

    for sent in sentences:
        if not sent or len(sent.split()) < 4:
            continue
        if _is_metadata_line(sent):
            continue
        # Skip table-blob sentences (very long lines = extracted table rows already captured)
        if len(sent) > 350:
            continue
        # Priority: caveat > missing > key signal > interpretation
        if _CAVEAT_CUES.search(sent):
            source_caveats.append(_compress(sent))
        elif _MISSING_CUES.search(sent):
            missing_receipts.append(_compress(sent))
        elif (
            _TICKER_PRICE_PAT.search(sent)
            or _BREADTH_PAT.search(sent)
            or _SESSION_PAT.search(sent)
            or _DATA_SOURCES.search(sent)
            or _is_table_grid_row(sent)
        ) and not _is_headline_line(sent, text):
            key_signals.append(_compress(sent))
        elif _INTERP_CUES.search(sent):
            interpretation.append(_compress(sent))

    # Auto-add: named data provider but not linked
    if data_providers and not primary_linked:
        missing_receipts.append(
            f"{', '.join(data_providers[:2])} data is named but not directly verified by this run."
        )
    # Auto-add: secondary article → no primary endpoint checked
    if source_type in ("secondary", "secondary_market_article", "news_article"):
        missing_receipts.append(
            "No linked filing, exchange quote, company release, or raw data endpoint "
            "was checked by this run."
        )
    # Phase 1.6: timeframe mismatch flag
    if _detect_timeframe_mismatch(text):
        missing_receipts.append(
            "Possible timeframe mismatch: opening summary uses directional-down language "
            "but listed index performance figures are positive. May reflect intraday recovery "
            "— verify against session-open vs. session-close data."
        )

    # Do not pass forward as
    dnpf: List[str] = []
    if source_type in ("secondary", "secondary_market_article", "news_article"):
        dnpf.append("Primary financial data — this is a secondary article.")
    has_otc_caveat = (
        any("OTC" in s.upper() or "prior close" in s.lower() for s in source_caveats)
        or "OTC" in " ".join(market_venues).upper()
    )
    if has_otc_caveat:
        dnpf.append("Live OTC market data (prices reflect prior close, not real-time).")
    # Unexplained large moves
    big_moves = re.findall(r"\b([A-Z]{2,5})\b[^.!?\n]{0,60}[-+]\d{2,}(?:\.\d+)?%", text)
    for ticker in list(dict.fromkeys(big_moves))[:2]:
        if ticker in _FAKE_TICKERS:
            continue
        if not re.search(
            rf"\b{re.escape(ticker)}\b.{{0,120}}"
            r"\b(because|due to|following|after|amid|on news|on volume)\b",
            text, re.I,
        ):
            dnpf.append(
                f"Proof of why {ticker} moved — cause is not established in this text."
            )
            break

    # Follow-up sources
    follow_ups: List[str] = []
    if market_venues and any(v.upper() in ("OTC", "OTC MARKETS") for v in market_venues):
        follow_ups.append("OTC Markets (otcmarkets.com) for real-time OTC quotes.")
    if data_providers:
        follow_ups.append(
            f"Direct {data_providers[0]} API or dashboard for raw data verification."
        )
    follow_ups.append(
        "Company investor-relations pages or SEC/SEDAR filings for any named move drivers."
    )

    return {
        "genre":                      "financial_market_snapshot",
        "source_type":                source_type,
        "primary_data_named":         named_srcs,
        "named_data_providers":       data_providers,
        "markets_venues_mentioned":   market_venues,
        "primary_data_verified":      primary_linked,
        "top_movers":                 top_movers,
        "key_signals":                key_signals[:8],
        "source_caveats":             source_caveats[:5],
        "interpretation_or_framing":  interpretation[:6],
        "missing_receipts":           missing_receipts[:6],
        "do_not_pass_forward_as":     dnpf[:5],
        "follow_up_sources":          follow_ups[:5],
    }


# Feed metadata lines (v1.8.10, RC10 run-25 gap 7): a pipeline feed
# header ("Source: Dealroom (secondary) — \"Z.ai's GLM-5.4 loops layers
# to rival 2-3T models at 750B parameters\"") is the pipeline's own
# framing, not the document's claim — and a section heading ("## A
# looped 30B test model beats its baseline...") is a title, not a
# sentence asserting a claim. Both used to mint as analyze key
# signals. A metadata line is never a key signal, caveat, missing
# receipt, or interpretation. The compare's own feed-header guard
# (v1.8.8 r2) covers the same label forms; this one also covers the
# "# Source N — ..." feed form and markdown headings.
# RC11 (B3, run-28): a table's column row ("Columns: GigaChat 4
# 708B, ...") is a header line, never a key signal either.
_METADATA_LINE_RE = re.compile(
    r"^(?:Source|Published|Fetched|URL|Author|Length|Coverage)\s*:"
    r"|^(?:#\s*Source\s*\d+\s*[\u2014\-])"
    r"|^(?:PRIMARY|SECONDARY|TERTIARY|COVERAGE)\s*[\u2014\-:]"
    r"|^(?:Columns?)\s*:"
    r"|^#{1,6}\s+",
    re.I,
)


def _is_metadata_line(sent: str) -> bool:
    return bool(_METADATA_LINE_RE.match(sent.strip()))


def _is_headline_line(sent: str, text: str) -> bool:
    """True when a sentence IS the document's headline: the first
    non-empty line, carrying no terminal sentence punctuation and
    short enough to be a title (RC11, B3, runs 27-28: the CnEVPost,
    TechTimes, and Crypto Briefing headlines minted as key signals
    because they carry a number — "$1.2 trillion", "35%", "31B" —
    and the generic signal test cannot tell a title from a claim).
    A first line that ends with a period is a sentence, not a title,
    and a headline elsewhere in the doc is not the doc's headline.
    Headlines are never KEY SIGNALS; they may still surface as a
    caveat or interpretation, so callers gate only the key-signal
    branch on this."""
    s = sent.strip()
    if not s or s[-1] in ".?!":
        return False
    if len(s.split()) > 25:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return bool(lines) and s == lines[0]


# v1.8.10b (RC10b, run-26 gap 7): explicit AI-generation
# disclosures. Unite.AI carries an AI-generated research-agent byline
# (Jonas Reeve) and the Sieve never surfaced it. These patterns are
# deliberately narrow — an explicit disclosure of AI authorship, not
# a mention of AI in passing ("we use AI to write" is a method claim,
# "this article is AI-generated" is a byline fact). Checked against
# the run 23–25 feeds for false positives before shipping.
_AI_GENERATED_BYLINE_RES = (
    re.compile(r"\bthis article is ai[\u2010-\u2015\- ]generated\b", re.I),
    re.compile(r"\bai[\u2010-\u2015\- ]generated (?:research agent|author|byline)\b", re.I),
    re.compile(r"\b(?:written|authored|generated) by an? ai\b", re.I),
    re.compile(r"\bartificial intelligence[\u2010-\u2015\- ]generated (?:article|content)\b", re.I),
    re.compile(r"\bthis (?:article|post|piece) was (?:written|generated|authored) using ai\b", re.I),
)


def detect_ai_generated_byline(text: str) -> Dict:
    """Return {'disclosed_ai_generated': bool, 'detail': str} for the document.

    True only when the document itself discloses AI authorship of
    the piece (an AI-generated byline / AI-generated article note).
    The field reports what the document DISCLOSES, not a detection
    of fact — v1.8.10b-first-party-rc10c (item 3) renames the old
    'ai_generated' boolean, which asserted the fact. A bare mention
    of AI in the body, or an AI tool named as a method, does not
    count. Neither does a DENIAL ("The researcher denied that this
    article is AI-generated") nor a QUOTATION about another article
    ('The website says "this article is AI-generated" about a
    different story') — the disclosure must be this document's own
    statement about this piece. The detail is the first matching
    sentence, truncated, so the caller can quote the disclosure
    instead of asserting it.
    """
    for sent in _split_sentences(text):
        s = sent.strip()
        for rx in _AI_GENERATED_BYLINE_RES:
            m = rx.search(s)
            if not m:
                continue
            # Denial: a denial verb before the disclosure, or a
            # negation directly governing it ("is not AI-generated",
            # "was never written by an AI"), is the opposite of a
            # disclosure. A distant "not" ("is not a robot, and this
            # article is AI-generated") does not govern the phrase
            # and must not suppress a real disclosure.
            _before = s[:m.start()]
            if re.search(
                    r"\b(?:denied|denies|deny|denying|refuted|refutes|"
                    r"rejected|rejects|disputed|disputes)\b", _before, re.I):
                continue
            if re.search(
                    r"(?:\b(?:is|was|were|are|be|been|being)\s+)?"
                    r"\b(?:not|never)\s*$", _before, re.I):
                continue
            # Quotation about another article: the disclosure phrase
            # inside double quotes, attributed to a third party or
            # marked as about a different story, is a quotation, not
            # this document's disclosure of its own authorship.
            _qspans = [(qm.start(), qm.end()) for qm in
                       re.finditer(r'"[^"]*"', s)]
            _in_quotes = any(a <= m.start() and m.end() <= b
                             for a, b in _qspans)
            _attributed = bool(re.search(
                r"\b(?:says|said|according to|writes|claims?|"
                r"reported|reportedly)\b", s, re.I))
            _other_story = bool(re.search(
                r"\b(?:different|another|other)\b[^.!?]{0,30}?"
                r"\b(?:story|article|piece|post)\b", s, re.I))
            if _in_quotes and (_attributed or _other_story):
                continue
            return {"disclosed_ai_generated": True,
                    "detail": s[:240] + ("…" if len(s) > 240 else "")}
    return {"disclosed_ai_generated": False, "detail": ""}


def _extract_generic(text: str, genre: str, source_type: str, source_url: str,
                     custody_downgraded: bool = False) -> Dict:
    sentences      = _split_sentences(text)
    data_providers = _find_data_providers(text)
    market_venues  = _find_market_venues(text)
    named_srcs     = _unique_ordered(data_providers + market_venues)
    primary_linked = bool(re.search(
        r"https?://(?:sec\.gov|sedarplus|edgar|doi\.org|arxiv\.org|pubmed)",
        text.lower(),
    ))

    key_signals: List[str] = []
    source_caveats: List[str] = []
    interpretation: List[str] = []
    missing_receipts: List[str] = []

    for sent in sentences:
        # RC11 (B1): a four-word scored sentence ("Both models
        # scored 76.4.") is a signal, not a fragment — the bare
        # decimal plus a metric cue is enough specificity to pass
        # the length filter. Anything shorter still drops.
        if not sent or (len(sent.split()) < 5
                        and not (_BARE_DECIMAL_RE.search(sent)
                                 and _METRIC_CUE_RE.search(sent))):
            continue
        if _is_metadata_line(sent):
            continue
        if _CAVEAT_CUES.search(sent):
            source_caveats.append(_compress(sent))
        elif _MISSING_CUES.search(sent):
            missing_receipts.append(_compress(sent))
        elif _is_key_signal_generic(sent) and not _is_headline_line(sent, text):
            key_signals.append(_compress(sent))
        elif _INTERP_CUES.search(sent):
            interpretation.append(_compress(sent))

    if not key_signals and custody_downgraded:
        # Arch review 2026-11-05 (v1.8.1): a source-type downgrade
        # without an explanation is an auditability defect. An empty
        # key_signals list must not be accepted when the classifier
        # made a consequential change to source custody — if no
        # supporting cue exists, the system says so rather than
        # manufacturing certainty.
        key_signals.append(
            "No supporting cue identified: the extractor found no "
            "key-signal sentence in this document, so the custody "
            "change is not backed by a named cue."
        )

    dnpf: List[str] = []
    if source_type in ("secondary", "news_article", "tertiary", "secondary_market_article"):
        dnpf.append("Primary source material — verify key claims at the original source.")
    if data_providers and not primary_linked:
        dnpf.append(
            f"Direct output from {data_providers[0]} — named but not linked or verified by this run."
        )

    follow_ups: List[str] = ["Primary source for each main claim."]
    if named_srcs:
        follow_ups.append(f"Direct source: {', '.join(named_srcs[:2])}.")

    return {
        "genre":                      genre,
        "source_type":                source_type,
        "primary_data_named":         named_srcs,
        "named_data_providers":       data_providers,
        "markets_venues_mentioned":   market_venues,
        "primary_data_verified":      primary_linked,
        # RC11 (B1): table-heavy docs mint more than 8 signals —
        # the run-28 primary's FCL/HLE rows (9th and 10th) were
        # being cut from the brief by the old cap. Twelve keeps a
        # table's later rows visible without turning the brief
        # into the document.
        "key_signals":                key_signals[:12],
        "source_caveats":             source_caveats[:5],
        "interpretation_or_framing":  interpretation[:6],
        "missing_receipts":           missing_receipts[:4],
        "do_not_pass_forward_as":     dnpf[:4],
        "follow_up_sources":          follow_ups[:4],
    }


# A dated feed header satisfies the timestamp requirement (RC11,
# D3, run-29): "November 27, 2026" in the header zone is a receipt
# date. Same pattern as signal_sieve._HEADER_MONTH_DATE_RE;
# duplicated here because signal_extract cannot import signal_sieve
# (circular import).
_HEADER_MONTH_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)"
    r"\s+\d{1,2},\s*\d{4}\b",
    re.I,
)


def _has_receipt_timestamp(text: str) -> bool:
    """True when the text carries a timestamp: an ISO date, a clock
    time, a time-zone token, or a month-name date in the feed-header
    zone (first 600 chars)."""
    if re.search(
            r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}:\d{2}\b"
            r"|\b(?:AM|PM|UTC|EST|PST|EDT|PDT)\b", text, re.I):
        return True
    return bool(_HEADER_MONTH_DATE_RE.search(text[:600]))


def _extract_x_news_post(text: str, source_type: str, source_url: str) -> Dict:
    """Extract a cautious receipt ladder for X/Twitter breaking-news posts."""
    # RC11 (B1): a bare-decimal parenthetical is the tail of the
    # previous sentence ("... decision index 2.1. (76.4)") — merge it
    # back before splitting, or the headline number is a one-word
    # fragment no rule can mint. Only decimals merge: "(2024)" is a
    # year, not a score tail.
    text = re.sub(r"\.\s+(\(\d+\.\d+\))", r" \1.", text)
    sentences = _split_sentences(text)
    urls = re.findall(r"https?://\S+", text)
    non_social_urls = [
        u for u in urls
        if not re.search(r"\b(?:x\.com|twitter\.com|t\.co)\b", u, re.I)
    ]
    official_links = [
        u for u in urls
        if re.search(r"\b(?:\.gov|police|fire|city|county|state|reuters|apnews|sec\.gov)\b", u, re.I)
    ]
    named_sources = _unique_ordered(
        re.findall(
            r"\b(Reuters|AP|Associated Press|AFP|BBC|CNN|NBC|ABC|CBS|"
            r"police|fire department|mayor|governor|officials?|local media|"
            r"court records?|filing|statement|press conference)\b",
            text,
            re.I,
        )
    )

    key_signals: List[str] = []
    source_caveats: List[str] = []
    interpretation: List[str] = []
    missing_receipts: List[str] = []

    for sent in sentences:
        if not sent or len(sent.split()) < 4:
            continue
        if _is_metadata_line(sent):
            continue
        if re.search(r"\b(unconfirmed|rumou?r|alleged|reportedly|sources?|if true|developing)\b", sent, re.I):
            source_caveats.append(_compress(sent))
        elif re.search(r"\b(link|statement|video|photo|filing|document|transcript|official|Reuters|AP)\b", sent, re.I) \
                and not _is_headline_line(sent, text):
            key_signals.append(_compress(sent))
        elif _INTERP_CUES.search(sent):
            interpretation.append(_compress(sent))
        elif re.search(r"\b(breaking|just in|update|confirmed|reports?)\b", sent, re.I) \
                and not _is_headline_line(sent, text):
            key_signals.append(_compress(sent))
        # RC11 (B1): a numbered claim with a metric cue is a signal
        # even without a receipt word — an announcement post's whole
        # content is its headline numbers ("#1 on ... decision index
        # 2.1 (76.4)", "100+ benchmarks"). Without this the run-29
        # primary minted ZERO key signals. The cue list is shared
        # with the generic rule so plurals and verb forms count.
        elif re.search(r"\d", sent) and _METRIC_CUE_RE.search(sent) \
                and not _is_headline_line(sent, text):
            key_signals.append(_compress(sent))

    if not official_links:
        missing_receipts.append("Official statement, primary document, raw video, or named wire/source link.")
    if not named_sources:
        missing_receipts.append("Named source for the claim, not just an account or repost chain.")
    if not _has_receipt_timestamp(text):
        missing_receipts.append("Timestamp/time zone for when the event was observed or confirmed.")
    if re.search(r"\b(screenshot|screen.?grab|image says|viral clip)\b", text, re.I):
        missing_receipts.append("Original media URL or archive, not a screenshot-only claim.")

    return {
        "genre": "x_news_post",
        "source_type": source_type,
        "primary_data_named": named_sources,
        "named_data_providers": named_sources,
        "markets_venues_mentioned": [],
        "primary_data_verified": bool(official_links),
        "key_signals": key_signals[:6],
        "source_caveats": source_caveats[:5],
        "interpretation_or_framing": interpretation[:5],
        "missing_receipts": missing_receipts[:6],
        "do_not_pass_forward_as": [
            "Confirmed fact unless matched to an official/source document or named wire report.",
            "Consensus report until at least one independent non-social receipt is checked.",
        ],
        "follow_up_sources": (
            ["Official/source link from the post.", "Independent non-social confirmation."]
            + ([f"Check linked source: {official_links[0]}"] if official_links else [])
            + ([f"Inspect non-social link: {non_social_urls[0]}"] if non_social_urls else [])
        )[:5],
    }


# ---------------------------------------------------------------------------
# Phase 1.6 helpers
# ---------------------------------------------------------------------------

def _detect_timeframe_mismatch(text: str) -> bool:
    """Return True when early-session directional-down language conflicts with
    positive index % changes reported later in the same document.

    Classic case: "indexes retreated early Thursday" followed by
    "S&P 500: +0.02%  |  Dow: +0.11%" — the early pullback resolved by
    close, but the opening framing survives as a false impression.
    """
    # Look for directional-down cues in the first ~400 chars (opening summary)
    early_text = text[:400]
    has_early_down = bool(re.search(
        r"\b(retreated?|fell|fallen|declined?|dropped?|pulled\s+back|"
        r"moved?\s+lower|edged?\s+lower|sold\s+off|under\s+pressure|"
        r"erased\s+gains?|gave?\s+back)\b",
        early_text, re.I,
    ))
    if not has_early_down:
        return False
    # Look for a positive % change alongside a major index name anywhere in doc
    has_positive_index = bool(re.search(
        r"\b(?:S&P|S&P\s+500|Dow|Nasdaq|Russell|DJIA)\b[^.!?\n]{0,50}[+]\d",
        text, re.I,
    ))
    return has_positive_index


def _extract_macro_update(text: str, source_type: str, source_url: str) -> Dict:
    """Signal brief extractor for global_macro_market_update genre.

    Separates macro data points, attributed official statements, regional
    sections, and auto-generates missing-receipt entries for each data domain.
    """
    sentences      = _split_sentences(text)
    data_providers = _find_data_providers(text)
    market_venues  = _find_market_venues(text)
    named_srcs     = _unique_ordered(data_providers + market_venues)
    primary_linked = bool(re.search(
        r"https?://(?:sec\.gov|sedarplus|edgar|bls\.gov|eurostat\.ec|"
        r"stat\.go\.jp|stats\.gov\.cn|doi\.org|arxiv)",
        text.lower(),
    ))

    key_signals: List[str] = []
    attributed_claims: List[str] = []
    source_caveats: List[str] = []
    missing_receipts: List[str] = []

    for sent in sentences:
        if not sent or len(sent.split()) < 4:
            continue
        if len(sent) > 400:
            continue
        if _CAVEAT_CUES.search(sent):
            source_caveats.append(_compress(sent))
        elif (
            _is_key_signal_generic(sent)
            and (_MACRO_INDICATORS.search(sent) or _MACRO_REGIONS.search(sent))
            and not _is_headline_line(sent, text)
        ):
            key_signals.append(_compress(sent))
        elif _ATTRIB_VERB.search(sent) and (
            re.search(r'["“]', sent) or re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", sent)
        ):
            attributed_claims.append(_compress(sent))
        elif _is_key_signal_generic(sent) and not _is_headline_line(sent, text):
            key_signals.append(_compress(sent))

    # Auto-generate missing receipts by data domain
    text_lower = text.lower()
    if re.search(r"\bcpi\b|\bppi\b|\bjobless claims\b|\bretail sales\b", text_lower):
        missing_receipts.append(
            "U.S. Bureau of Labor Statistics (BLS) — primary source for CPI, PPI, and jobless claims data."
        )
    if re.search(r"\b(?:europe|eurozone|ecb|stoxx|ftse)\b", text_lower):
        missing_receipts.append(
            "Eurostat and ECB — primary sources for Eurozone GDP, inflation, and monetary policy data."
        )
    if re.search(r"\b(?:japan|nikkei|boj|bank of japan)\b", text_lower):
        missing_receipts.append(
            "Japan Statistics Bureau / Bank of Japan — primary sources for Japan CPI and rate decisions."
        )
    if re.search(r"\b(?:china|pboc|csi|caixin)\b", text_lower):
        missing_receipts.append(
            "China National Bureau of Statistics / PBOC — primary sources for China PMI and trade data."
        )
    if data_providers and not primary_linked:
        missing_receipts.append(
            f"{', '.join(data_providers[:2])} data cited but no direct primary endpoint was checked by this run."
        )
    if not missing_receipts:
        missing_receipts.append(
            "No linked primary data endpoints checked by this run — verify each indicator at its originating agency."
        )

    dnpf: List[str] = [
        "Primary financial data — this is a secondary market update summarizing official releases.",
    ]
    follow_ups: List[str] = [
        "BLS.gov (U.S. CPI, PPI, jobless claims, retail sales).",
        "Central bank transcripts and press conferences for any quoted official statements.",
    ]
    if market_venues:
        follow_ups.append(
            f"Exchange data for index quotes: {', '.join(market_venues[:3])}."
        )

    return {
        "genre":                      "global_macro_market_update",
        "source_type":                source_type,
        "primary_data_named":         named_srcs,
        "named_data_providers":       data_providers,
        "markets_venues_mentioned":   market_venues,
        "primary_data_verified":      primary_linked,
        "key_signals":                key_signals[:10],
        "attributed_claims":          attributed_claims[:5],
        "source_caveats":             source_caveats[:4],
        "interpretation_or_framing":  [],
        "missing_receipts":           missing_receipts[:6],
        "do_not_pass_forward_as":     dnpf[:3],
        "follow_up_sources":          follow_ups[:5],
    }


def _extract_strategy_commentary(text: str, source_type: str, source_url: str) -> Dict:
    """Signal brief extractor for investment_strategy_commentary genre.

    Extracts allocation views (overweight/underweight/neutral),
    forward-looking projections, and the house-view disclaimer.
    """
    sentences      = _split_sentences(text)
    data_providers = _find_data_providers(text)
    market_venues  = _find_market_venues(text)
    named_srcs     = _unique_ordered(data_providers + market_venues)
    primary_linked = bool(re.search(
        r"https?://(?:sec\.gov|sedarplus|edgar|doi\.org|arxiv)", text.lower()
    ))

    investment_views: List[str] = []
    forward_looking: List[str] = []
    source_caveats: List[str] = []
    missing_receipts: List[str] = []

    for sent in sentences:
        if not sent or len(sent.split()) < 4:
            continue
        if len(sent) > 400:
            continue
        if _CAVEAT_CUES.search(sent):
            source_caveats.append(_compress(sent))
        elif _ALLOCATION_TERMS.search(sent) and (
            re.search(r"\b(overweight|underweight|neutral|upgrade|downgrade)\b", sent, re.I)
        ):
            investment_views.append(_compress(sent))
        elif _FORWARD_LOOKING.search(sent):
            forward_looking.append(_compress(sent))
        elif _is_key_signal_generic(sent) and not _is_headline_line(sent, text):
            investment_views.append(_compress(sent))

    # Auto-generate missing receipts for underlying datasets cited
    text_lower = text.lower()
    if re.search(r"\bearnings\b|\beps\b|\brevenue\b", text_lower):
        missing_receipts.append(
            "Underlying earnings dataset — verify S&P 500 EPS projections at FactSet, Bloomberg, or LSEG."
        )
    if re.search(r"\bspreads?\b|\bdefault\b|\byield\b", text_lower):
        missing_receipts.append(
            "Credit spread source — verify high-yield / investment-grade spreads at ICE BofA or Bloomberg."
        )
    if re.search(r"\binflation\b|\btips\b|\blinkers\b", text_lower):
        missing_receipts.append(
            "Inflation data — verify CPI/PCE projections at BLS.gov or Federal Reserve."
        )
    missing_receipts.append(
        "No independent primary data checked by this run — these are institutional allocation views, not raw data."
    )

    house_view_warning: List[str] = [
        "This commentary represents the asset manager's house view — "
        "allocation calls may reflect their own positioning and fee interests."
    ]

    dnpf: List[str] = [
        "Primary financial data — this is institutional investment strategy commentary.",
        "Independent research — verify tactical views against other asset managers or primary data.",
    ]
    follow_ups: List[str] = [
        "Full BlackRock Investment Institute commentary for complete methodology and disclosures.",
        "Primary data sources for each cited market statistic (earnings, spreads, yields).",
        "Compare allocation views with other institutional outlooks for cross-source perspective.",
    ]

    return {
        "genre":                      "investment_strategy_commentary",
        "source_type":                source_type,
        "primary_data_named":         named_srcs,
        "named_data_providers":       data_providers,
        "markets_venues_mentioned":   market_venues,
        "primary_data_verified":      primary_linked,
        "key_signals":                investment_views[:8],
        "investment_views":           investment_views[:8],
        "forward_looking_claims":     forward_looking[:6],
        "house_view_warning":         house_view_warning,
        "source_caveats":             source_caveats[:4],
        "interpretation_or_framing":  forward_looking[:4],
        "missing_receipts":           missing_receipts[:6],
        "do_not_pass_forward_as":     dnpf[:3],
        "follow_up_sources":          follow_ups[:4],
    }


def extract_signal_brief(
    text: str,
    genre: str,
    source_type: str,
    source_url: str = "",
    custody_downgraded: bool = False,
) -> Dict:
    """Return structured signal brief. Dispatches to genre-specific extractor.

    custody_downgraded marks a consequential custody change (a declared
    high-trust type not kept at full confidence, or a genre mismatch);
    the generic extractor must not accept an empty key_signals list in
    that case (Arch review 2026-11-05, v1.8.1).

    v1.8.6, P4: when the extraction finds no key signal in any genre,
    the brief carries an explicit extraction_note saying so, instead
    of silently presenting an empty list.
    """
    if genre == "financial_market_snapshot":
        brief = _extract_financial(text, source_type, source_url)
    elif genre == "global_macro_market_update":
        brief = _extract_macro_update(text, source_type, source_url)
    elif genre == "investment_strategy_commentary":
        brief = _extract_strategy_commentary(text, source_type, source_url)
    elif genre == "x_news_post":
        brief = _extract_x_news_post(text, source_type, source_url)
    else:
        brief = _extract_generic(text, genre, source_type, source_url,
                                 custody_downgraded=custody_downgraded)
    # v1.8.10b (RC10b, run-26 gap 7): AI-generated byline disclosure.
    # Genre-agnostic, because a byline fact belongs to the document,
    # not to one extractor: when the document discloses that the
    # piece itself is AI-generated (an AI-generated research-agent
    # byline, an "this article is AI-generated" note), the brief says
    # so explicitly instead of leaving the reader to notice the
    # byline. A bare mention of AI in the body does not count — see
    # detect_ai_generated_byline.
    brief["ai_generated_byline"] = detect_ai_generated_byline(text)
    # v1.8.6, P4: an empty key_signals list says so explicitly, in any
    # genre — never silently present an empty extraction as a signal.
    # (The v1.8.1 downgrade sentinel inside _extract_generic already
    # fills key_signals for downgraded docs, so this fires only where
    # the extraction genuinely found nothing.)
    if not brief.get("key_signals"):
        brief["extraction_note"] = (
            "No supported signal extracted: the extractor found no "
            "key-signal sentence in this document."
        )
    return brief

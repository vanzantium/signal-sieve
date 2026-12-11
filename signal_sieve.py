#!/usr/bin/env python3
"""
signal_sieve.py — heuristic signal-to-noise and source-custody assessor.

Zero-dependency pre-belief filter. It does NOT fact-check the world; it audits
whether text behaves like signal/noise, well/weakly sourced, calibrated/over-
certain, neutral/pressured, or incentive-shaped.

QUICK START
-----------
Command line:
  python signal_sieve.py --demo --pretty
  python signal_sieve.py --text "claim here" --pretty
  python signal_sieve.py --file article.txt --source-type secondary
  cat article.txt | python signal_sieve.py --stdin --json

Library:
  from signal_sieve import analyze
  result = analyze(text, source_type="auto", source_name="Reuters",
                   source_url="https://reuters.com/...")
  # result is a JSON-serializable dict

PIPELINE PATTERN
----------------
  result = analyze(text, source_type="auto")
  if result["recommended_action"] in {"drop", "reject"}:
      # refuse, re-prompt, or warn
  else:
      # feed result["questions_to_ask"] back into the model as a refinement step
      # weight confidence by result["confidence_band"] not single overall_confidence

OUTPUT SCHEMA (stable keys)
---------------------------
  recommended_action  : use_as_anchor | verify_primary | treat_as_lead | seek_receipts | drop | reject
  triage_summary      : one-line summary for fast routing / downstream AI
  verdict             : human-readable summary
  scores              : dict of 0-1 floats (gap is -1..1)
  confidence_band     : {"low": float, "high": float}
  custody_label       : human-readable source custody description
  custody_warning_level: clean | watch | weak | uncertain | mismatch
                        ('mismatch' only when the caller declared a source type
                         the text contradicts; 'uncertain' when undeclared/auto
                         and inference is weak)
  evidence_breakdown  : {"anchored": int, "unanchored": int}
  flags               : [str, ...]
  questions_to_ask    : [str, ...]
  ai_instruction      : str
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

# signal_extract is optional (Phase 1.2); signal_sieve stays zero-dependency standalone
try:
    from signal_extract import (
        detect_genre,
        build_custody_breakdown,
        build_evidence_shape,
        extract_signal_brief,
    )
    _EXTRACT_AVAILABLE = True
except ImportError:
    _EXTRACT_AVAILABLE = False

try:
    from signal_sieve_i18n import analyze as analyze_language_layer
    _I18N_AVAILABLE = True
except ImportError:
    _I18N_AVAILABLE = False

# ---------------------------------------------------------------------------
# Regex patterns (English-only heuristics)
# ---------------------------------------------------------------------------

CERTAINTY = re.compile(
    r"\b(always|never|everyone|no one|undeniable|irrefutable|proven|proves|proof|"
    r"definitely|certainly|clearly|obviously|guaranteed|without doubt|no doubt|"
    r"settled science|the science is settled|impossible|cannot be wrong|100%|zero chance)\b",
    re.I,
)
HEDGES = re.compile(
    r"\b(may|might|could|appears|seems|suggests|indicates|roughly|approximately|"
    r"preliminary|uncertain|unresolved|likely|unlikely|plausible|possible|"
    r"limited evidence|early evidence|according to|we do not know|not enough data)\b",
    re.I,
)
HYPE = re.compile(
    r"\b(breakthrough|revolutionary|game[- ]changing|groundbreaking|shocking|"
    r"miracle|secret|one weird trick|they don't want you to know|exclusive|"
    r"mind[- ]blowing|incredible|unbelievable|explosive|bombshell|wake up|"
    r"mainstream media won't tell you|experts hate|hidden truth)\b",
    re.I,
)
URGENCY = re.compile(
    r"\b(act now|hurry|limited time|before it'?s too late|share this|"
    r"must watch|must read|do your own research|open your eyes|don't wait|"
    r"they are coming|final warning|last chance|gets deleted|banned)\b",
    re.I,
)
EVIDENCE_MARKERS = re.compile(
    r"\b(dataset|raw data|benchmarks?|methodology|sample size|n\s*=|confidence interval|"
    r"p[- ]value|appendix|supplementary|replication|trial|control group|"
    r"filing|court record|transcript|audit|minutes|invoice|receipt|photo metadata|"
    r"source code|commit|log file|primary source|full report|downloaded data|"
    r"direct quote|interview transcript|official record|SEC|10-Q|EDGAR|limitations section)\b",
    re.I,
)
# v1.8.8 r2: "benchmark" joins the evidence markers — in this system's
# domain (model releases) a benchmark citation with a number nearby is
# anchored evidence, and news articles carry almost none of the
# research-grade markers above, so their evidence_breakdown read 0/0
# (run-17 gap 10, Digital Trends).
# Specificity: numbers-with-units, ISO dates, named dates, times, proper-noun pairs, URLs, n=
SPECIFICITY = re.compile(
    r"(https?://\S+|\b\d{4}-\d{2}-\d{2}\b|\b\w+ \d{1,2}, \d{4}\b|\b\d{1,2}:\d{2}\b|"
    r"\b\d+(?:\.\d+)?\s?(?:%|percent|bps|basis points|million|billion|kg|km|miles|hours|days|weeks|months|years|usd|cad|\$|B|M)\b|"
    r"\$\d+(?:\.\d+)?[BMK]?|\bn\s*=\s*\d+|\b[A-Z][a-z]+\s+[A-Z][a-z]+\b)"
)
# Wider window for anchoring evidence markers — any number, URL, date, or proper-noun pair
SPEC_WINDOW = re.compile(
    r"(https?://\S+|\b\d{4}-\d{2}-\d{2}\b|\b\w+ \d{1,2}, \d{4}\b|\b\d+(?:[.,]\d+)?\b|\$\d|\bn\s*=|\b[A-Z][a-z]+\s+[A-Z][a-z]+\b)"
)
LOGIC = re.compile(
    r"\b(because|therefore|however|although|unless|if|then|so that|whereas|"
    r"compared with|relative to|caused by|correlated with|mechanism|tradeoff|"
    r"limitation|counterpoint|alternative explanation|alternative explanations|bias|excluded|though)\b",
    re.I,
)
BIAS_INCENTIVE = re.compile(
    r"\b(our product|our platform|investors?|shareholders?|sponsored|affiliate|"
    r"paid partnership|press release|partnered with|we are excited|"
    r"political action|donate|subscribe|buy now|use code|limited offer|"
    r"my course|my newsletter|my book|my token|financial interest)\b",
    re.I,
)
ATTACK_LANGUAGE = re.compile(
    r"\b("
    r"idiots?|morons?|traitors?|evil|degenerates?|sheep|NPCs?|cultists?|shills?|"
    r"enem(?:y|ies)\s+of|vermin|parasites?|subhuman|"
    r"destroy(?:ed|ing|s)?\s+(?:them|the country)|"
    r"lock(?:ed)?\s+(?:them|him|her|people|those|us)\s*up|"
    r"must\s+be\s+(?:jailed|imprisoned|locked\s+up|purged|removed|eradicated)|"
    r"should\s+be\s+(?:jailed|imprisoned|locked\s+up|purged)|"
    r"purged?|eradicated?|exterminated?"
    r")\b",
    re.I,
)
CONNECTIVES = re.compile(
    r"\b(therefore|because|however|although|despite|since|thus|"
    r"consequently|furthermore|moreover|nevertheless|whereas|"
    r"as a result|in contrast|for this reason|by contrast|given that|"
    r"it follows that|on the other hand|in turn|this means|which means)\b",
    re.I,
)
FILLER = re.compile(
    r"\b(very|really|basically|actually|literally|sort of|kind of|"
    r"at the end of the day|needless to say|it is important to note|"
    r"as everyone knows|of course|trust me)\b",
    re.I,
)
QUOTE_PAT = re.compile(r"[\u201c\"][^\u201d\"]{20,}[\u201d\"]")
ATTRIBUTION_VERB = re.compile(
    r"\b(said|told|stated|wrote|noted|reported|added|explained|argued|"
    r"asked|replied|warned|testified|confirmed|denied|tweeted|posted)\b",
    re.I,
)
NAME_PAT = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")

# ---------------------------------------------------------------------------
# Source-type weights, labels, URL classes
# ---------------------------------------------------------------------------

SOURCE_TYPE_WEIGHTS = {
    "first_hand": 0.90,
    "primary": 0.88,
    "regulatory_filing": 0.92,
    "official": 0.78,
    "official_release": 0.78,
    "expert": 0.72,
    "secondary": 0.62,
    "secondary_market_article": 0.62,
    "news_article": 0.62,
    "tertiary": 0.42,
    "anonymous": 0.30,
    "social": 0.28,
    "social_post": 0.28,
    "opinion": 0.35,
    "opinion_article": 0.35,
    "unknown": 0.25,
}
SOURCE_LABELS = {
    "first_hand": "FIRST-HAND / direct witness",
    "primary": "PRIMARY / raw record or research",
    "regulatory_filing": "REGULATORY FILING / primary compliance record",
    "official": "OFFICIAL / institution statement, incentive-shaped",
    "official_release": "OFFICIAL RELEASE / company or institutional statement",
    "expert": "EXPERT / named interpretation",
    "secondary": "SECONDARY / reporting or analysis",
    "secondary_market_article": "SECONDARY MARKET ARTICLE / article-layer, not raw data",
    "news_article": "NEWS ARTICLE / secondary reporting",
    "tertiary": "TERTIARY / summary of summaries",
    "anonymous": "ANONYMOUS / weak custody",
    "social": "SOCIAL / high drift risk",
    "social_post": "SOCIAL POST / high drift risk",
    "opinion": "OPINION / argument, not evidence",
    "opinion_article": "OPINION ARTICLE / argument, not evidence",
    "unknown": "UNKNOWN / custody not established",
}

# Genre → effective source type (used by genre-aware resolution)
_GENRE_TO_SOURCE_TYPE = {
    "financial_market_snapshot":      "secondary_market_article",
    "global_macro_market_update":     "secondary_market_article",  # Phase 1.6
    "investment_strategy_commentary": "secondary_market_article",  # Phase 1.6
    "news_article":                   "secondary",
    "x_news_post":                    "social",
    "official_release":               "official",
    "regulatory_filing":              "primary",
    "opinion_article":                "opinion",
    "social_post":                    "social",
}
_HIGH_TRUST_TYPES = {"first_hand", "primary", "official", "expert", "regulatory_filing"}
_ARTICLE_GENRES = {
    # Only genres that clearly contradict a declared high-trust type.
    # "generic_article" is the fallback and does NOT trigger mismatch —
    # a genuine SEC filing or research paper may not match any positive signal.
    "financial_market_snapshot", "global_macro_market_update",  # Phase 1.6
    "investment_strategy_commentary",                            # Phase 1.6
    "news_article", "opinion_article", "social_post", "x_news_post",
}
# Form/role compatibility (Arch design note 2026-11-01): a declared document
# FORM ("article") vs an inferred evidentiary ROLE ("secondary") is not a
# custody conflict — an ordinary article being secondary is exactly what to
# expect. Format and role are different axes; only genuinely meaningful
# disagreements (e.g. declared PRIMARY, inferred SECONDARY) stay flagged.
_FORM_TYPES = {"article", "news_article", "generic_article"}
_ROLE_TYPES = {"secondary", "secondary_market_article", "news_article"}
# Opinion/stance types (RC11, F2): "opinion" is a genre/stance signal,
# not a source-type contradiction — an opinionated secondary is still
# a secondary, so it is compatible with a declared secondary or form.
_OPINION_TYPES = {"opinion", "opinion_article"}
# Genres a first-party announcement overrides (v1.8.9, run-20 gap 5):
# the genre detector keys on $ amounts and index names and cannot see
# voice, so a vendor announcement lands as a market snapshot or news
# article. Regulatory filings, X posts and social posts keep their own
# genre — the override is about article-form secondary genres only.
_GENRE_OVERRIDE_ANNOUNCEMENT = {
    "financial_market_snapshot", "global_macro_market_update",
    "investment_strategy_commentary", "news_article", "opinion_article",
}
_FINANCIAL_SECONDARY_GENRES = {
    "financial_market_snapshot", "global_macro_market_update",
    "investment_strategy_commentary",
}
INSTITUTIONAL_DOMAINS = (".gov", ".edu", ".mil", ".int")
ACADEMIC_HOSTS = (
    # v1.8.4 (Arch review 2026-11-06): these must be complete hostnames,
    # not fragments — matching is exact-or-subdomain (see
    # _host_is_or_subdomain), so the old partial entries "pubmed.ncbi"
    # and "ncbi.nlm.nih" are written out in full. A partial entry would
    # silently stop matching under strict matching.
    "doi.org", "arxiv.org", "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
    "jstor.org", "nature.com", "science.org", "ssrn.com", "stanford.edu",
)
SOCIAL_HOSTS = (
    "x.com", "twitter.com", "reddit.com", "tiktok.com",
    "facebook.com", "youtube.com", "instagram.com", "t.me",
    "truthsocial.com", "bsky.app",
)
X_NEWS_RECEIPTS = re.compile(
    r"\b(official\s+(?:statement|record|filing|release)|press\s+conference|"
    r"court\s+record|police\s+statement|fire\s+department|agency\s+statement|"
    r"Reuters|Associated\s+Press|AP|AFP|BBC|source\s+link|video|raw\s+video|"
    r"transcript|document|filing|archive|full\s+clip|livestream)\b",
    re.I,
)
X_NEWS_WEAK_CHAIN = re.compile(
    r"\b(unconfirmed|rumou?r|alleged(?:ly)?|reportedly|sources?\s+say|"
    r"people\s+are\s+saying|hearing|if\s+true|developing|early\s+reports?|"
    r"screenshot|screen.?grab|viral\s+clip|no\s+source|trust\s+me)\b",
    re.I,
)
X_ENGAGEMENT_BAIT = re.compile(
    r"\b(share\s+this|retweet|repost|follow\s+for\s+updates|dm\s+me|"
    r"turn\s+on\s+notifications|like\s+and\s+share|they\s+will\s+delete\s+this)\b",
    re.I,
)
X_TIMESTAMP = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}\s?(?:AM|PM|UTC|EST|EDT|CST|CDT|MST|MDT|PST|PDT)?)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Scores:
    signal: float
    noise: float
    pressure: float
    source_custody: float
    source_custody_raw: float
    source_custody_adjusted: float
    certainty_bias: float
    specificity: float
    evidence: float
    attribution: float
    bias_risk: float
    manipulation_risk: float
    certainty_to_evidence_gap: float
    internal_coherence: float
    overall_confidence: float


@dataclass
class Assessment:
    kind: str = "heuristic"
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_name: str = "unknown"
    source_type: str = "unknown"
    declared_source_type: str = "unknown"
    inferred_source_type: str = "unknown"
    source_type_confidence: float = 0.0
    source_url: str = ""
    word_count: int = 0
    language_note: str = ""
    language: Dict = field(default_factory=dict)
    language_assessment: Dict = field(default_factory=dict)
    verdict: str = ""
    recommended_action: str = ""
    triage_summary: str = ""
    scores: Scores | None = None
    confidence_band: Dict[str, float] = field(default_factory=dict)
    custody_label: str = ""
    custody_warning_level: str = "clean"
    evidence_breakdown: Dict[str, int] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)
    evidence_clues: List[str] = field(default_factory=list)
    pressure_clues: List[str] = field(default_factory=list)
    questions_to_ask: List[str] = field(default_factory=list)
    ai_instruction: str = ""
    # Phase 1.2 additions (present when signal_extract.py is available)
    source_genre: str = "generic_article"
    custody_breakdown: Dict = field(default_factory=dict)
    evidence_shape: Dict = field(default_factory=dict)
    signal_brief: Dict = field(default_factory=dict)
    # RC11 (B2): top-level key_signals, derived from the same minting
    # pass as signal_brief — one source of truth, so the two signal
    # surfaces can never disagree again.
    key_signals: List[str] = field(default_factory=list)
    x_post_assessment: Dict = field(default_factory=dict)
    # v1.8.9 (run-20 gap 11b): footer sponsorship / funding disclosure
    # (kind/org/snippet) — a directional-bias signal, recorded not scored.
    sponsorship_disclosure: Dict = field(default_factory=dict)

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def count_matches(pattern: re.Pattern, text: str) -> int:
    return len(pattern.findall(text))


def snippets_for(pattern: re.Pattern, text: str, max_items: int = 5) -> List[str]:
    """Return short context windows around regex hits for human auditing."""
    out: List[str] = []
    for m in pattern.finditer(text):
        start = max(0, m.start() - 60)
        end = min(len(text), m.end() + 60)
        s = re.sub(r"\s+", " ", text[start:end].replace("\n", " ")).strip()
        out.append(s)
        if len(out) >= max_items:
            break
    return out


def sentence_split(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def looks_non_english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20:
        return False
    ascii_ratio = sum(1 for c in letters if c.isascii()) / len(letters)
    if ascii_ratio >= 0.70:
        return False
    return not (LOGIC.search(text) or HEDGES.search(text) or CERTAINTY.search(text))

# ---------------------------------------------------------------------------
# Source-type inference and resolution
# ---------------------------------------------------------------------------

def _host_is_or_subdomain(host: str, trusted: str) -> bool:
    """True when host IS the trusted host or a subdomain of it.

    v1.8.4 (Arch review 2026-11-06): the old check was a substring
    match (`trusted in host`), so "stanford.edu.attacker.com",
    "notnature.com" and "arxiv.org.evil.com" all counted as academic
    hosts — an untrusted hostname merely containing a recognizable
    academic string was treated as first-party evidence. A substring
    is not a domain relationship: the trusted name must be the whole
    host or its suffix after a label boundary.
    """
    return host == trusted or host.endswith("." + trusted)


# Anonymous/rumor cues, word-boundary matched (v1.8.7, B1): a substring
# check made an outlet name mint an anonymous inference — "MacRumors"
# contains "rumor" — so these only fire on standalone words. Plurals
# ("anonymous sources", "rumors") still count.
_ANONYMOUS_CUES_RE = re.compile(
    r"\b(?:anonymous sources?|sources? familiar|unnamed sources?|rumou?rs?|leaked)\b",
    re.I,
)


def _infer_source_type_from_signals(text: str, source_url: str = "") -> str:
    """Infer source type from text content and URL signals only."""
    t = text.lower()
    host = urlparse(source_url).netloc.lower() if source_url else ""
    if any(_host_is_or_subdomain(host, h) for h in SOCIAL_HOSTS):
        return "social"
    if any(host.endswith(d) for d in INSTITUTIONAL_DOMAINS):
        return "official"
    if any(_host_is_or_subdomain(host, h) for h in ACADEMIC_HOSTS):
        return "primary"
    if _ANONYMOUS_CUES_RE.search(t):
        return "anonymous"
    # v1.8.8 r2: "press release" counts only in the header zone (the
    # first 600 chars) — a document's FORM is declared up top. A body
    # mention ("not from the official press release") is reporting
    # about a press release, not being one (run-17 gap 9b).
    if "press release" in t[:600] or "we are excited to announce" in t:
        return "official"
    # Hosted release artifact (Arch review 2026-11-05, v1.8.1): a
    # vendor's own release artifact hosted on a third-party page (a
    # model card on Hugging Face, a release on GitHub) is the
    # publisher's own document. Ownership is established by the
    # hierarchy in _hosted_release_artifact — an org-name match alone
    # never fires this, and (v1.8.3, Arch notes 2026-11-06) a
    # namespace match alone never fires it either: only trusted
    # ownership evidence does, and none is available to this system
    # yet. Checked here, after the rumor veto above but
    # before the weak secondary cues ("reported", "according to"),
    # which misfire on release tables ("results reported alongside...").
    if _hosted_release_artifact(text, source_url)[0]:
        return "primary"
    if re.search(r"\b(?:abstract|methodology|sample size|doi|preprint|sec 10-q|edgar|filing)\b", t):
        return "primary"
    # v1.8.10 (RC10, run-24 gap 8): first-person research conduct
    # outranks the opinion check below. An essay-form piece in which
    # the authors report THEIR OWN measurements ("we measure progress
    # on this key substrate", "our internal perplexity measurements")
    # IS primary research, even when it also says "I think" once —
    # the single "I think" used to infer "opinion" and cap a declared
    # primary at 0.40. _first_person_research carries the third-party
    # attribution veto, so a doc reporting on OTHERS' work never
    # fires this; a pure op-ed with no research conduct falls through
    # to the opinion check as before. Returns "primary" (not
    # "first_hand"): the declared type for these docs is "primary",
    # and the inferred-primary gate already treats first-person
    # research as positive first-party evidence.
    if _first_person_research(text)[0]:
        return "primary"
    # v1.8.10 (RC10, run-24 gap 8): word-boundary cues, not substrings
    # — "OpenAI saw transformative capabilities" used to trip "i saw"
    # inside "OpenAI saw", and "doing" tripped "doi". A first-hand
    # inference needs the author saying "I saw", not a company name
    # that happens to contain the letters.
    if re.search(r"\bi (?:saw|recorded|measured)\b|\bmy experience\b", t):
        return "first_hand"
    if re.search(r"\b(?:opinion|essay)\b|\bi think\b|\bmy take\b", t):
        return "opinion"
    # RC11 (D1): the reporting-verb cues go through the same
    # self-quotation exemptions as the first-party voice checks —
    # "according to" quoting the source's own CEO, or "reported" on
    # the source's own scores, is not secondary reporting.
    if any(_secondary_cue_present(c, text, t)
           for c in ("reported", "according to", "sources said")) \
            or _says_cue_fires(text, t) \
            or _announcement_reference_fires(text, t):
        return "secondary"
    return "unknown"


def infer_source_type(text: str, source_type: str = "unknown", source_url: str = "") -> str:
    if source_type and source_type not in ("auto", "unknown"):
        return source_type.lower()
    return _infer_source_type_from_signals(text, source_url)


def resolve_source_type(declared: str, text: str, source_url: str = "") -> Tuple[str, str, str, float]:
    """Resolve effective source_type, returning (effective, declared_norm, inferred, confidence).

    A declared type that contradicts inferred signals drops confidence and flags
    a potential laundering attempt (e.g. passing source_type='primary' for a rumor).
    """
    declared_norm = (declared or "unknown").lower()
    inferred = _infer_source_type_from_signals(text, source_url)
    if declared_norm in ("auto", "unknown", ""):
        return inferred, declared_norm, inferred, 0.75 if inferred != "unknown" else 0.30
    if inferred == "unknown" or inferred == declared_norm:
        return declared_norm, declared_norm, inferred, 0.90
    if declared_norm in _FORM_TYPES and inferred in _ROLE_TYPES:
        # Declared form vs inferred role: compatible, not a mismatch.
        # Resolve to the role at match confidence so no low-confidence
        # "contradicts inferred" flag fires downstream.
        return inferred, declared_norm, inferred, 0.90
    # RC11 (F2): "opinion" is a genre/stance signal, not a
    # source-type contradiction — an opinionated secondary is still
    # a secondary. A declared secondary keeps its type at match
    # confidence; a declared form resolves to the opinion role.
    if declared_norm in _ROLE_TYPES and inferred in _OPINION_TYPES:
        return declared_norm, declared_norm, inferred, 0.90
    if declared_norm in _FORM_TYPES and inferred in _OPINION_TYPES:
        return inferred, declared_norm, inferred, 0.90
    return declared_norm, declared_norm, inferred, 0.40

# First-party announcement voice: the publisher speaking about its own
# action or policy ("we are announcing/introducing/supporting ...").
# Contractions count: "we're announcing" is the same voice as "we are
# announcing" — the v1.7.0 pattern required whitespace after "we" and
# missed every contracted announcement (Sieve gap 2026-11-04: Google's
# "Today, we're announcing our plans..."). This outranks a URL token
# ("blog") when deciding whether a declared high-trust type is really an
# article: a company blog post announcing its own policy IS a primary
# source. Secondary-reporting cues ("reported", "according to",
# "sources said") veto the exemption — a post reporting on others is
# not a first-party announcement, whatever its verbs.
_ANNOUNCEMENT_RE = re.compile(
    r"\bwe\s*(?:'re|are|will|have)?\s*"
    r"(?:announc|introduc|launch|publish|releas|roll\s*out|implement|support|offer|build|develop)"
    r"|"
    r"\btoday\s*,?\s*we\s*(?:'re|are|will)?\s*"
    r"(?:announc|introduc|launch|support)",
    re.I,
)
_SECONDARY_REPORTING_CUES = ("reported", "according to", "sources said", "sources say")
# Third-party attribution cues (Arch review 2026-11-04): the claim's
# ORIGIN is someone else, not the publisher. A first-party channel
# discussing somebody else's research is not primary evidence FOR that
# research, even when the channel itself is first-party. "Our study"
# (first-person possessive) is not a third-party cue; "a study by X"
# and "researchers found" are.
_THIRD_PARTY_ATTRIBUTION_CUES = (
    "according to", "announced by", "researchers found", "researchers at",
    "a study by", "study conducted by", "research conducted by",
)
# First-person research conduct: the authors speaking about work THEY did
# ("we conducted / enrolled / randomized / measured ...", "our study /
# trial / research ..."). This is authorship evidence — the document's
# own voice claiming the work — where a bare DOI is only a citation.
# Same vetoes as the announcement voice: a third party quoting the
# researchers, or reporting on them, does not inherit their voice.
# v1.8.4 (Arch review 2026-11-06): this replaces the DOI as the gate's
# research evidence. A DOI proves the cited work exists; it does not
# prove THIS document authored it. The pinned trial abstract
# (primary_abstract_auto) passes through this route, not its DOI.
# v1.8.10 (RC10, run-24 gap 1): essay-form first-person research
# voice. A research essay speaks in the present and the continuous
# ("the primary way we measure progress", "we have been tracking
# the perplexity", "we report the numbers", "our internal
# perplexity measurements", "our current main evaluation dataset")
# — none of which the past-tense verb list caught. Auxiliaries
# ("have been", "are", "have") are allowed between "we" and the
# verb; the -ing/present forms track/measure/monitor/report/publish
# join the list. "Track" counts only in the continuous/auxiliary
# form ("we have been tracking") — bare "we track" is also how a
# news outlet talks about a market, so it stays out. The possessive
# nouns gain the concrete research artifacts "measurements" and
# "dataset" ("our data" stays out: too generic). Singular "I"
# forms stay out too — "I believe" / "I think" are opinion cues,
# not authorship evidence.
_RESEARCH_CONDUCT_RE = re.compile(
    r"\bwe\s+(?:also\s+)?(?:have\s+been\s+|are\s+|have\s+|were\s+)?"
    r"(?:conducted|enrolled|randomi[sz]ed|measured|analy[sz]ed|tested|evaluated|recruited|treated"
    r"|measure|track(?:ing|ed)?|monitor(?:ing|ed)?|report(?:ing|ed)?|publish(?:ing|ed)?"
    # RC11 (D1, run-28): a technical report presents its own model
    # ("We present GigaChat 4"), adapts runners ("We adapted the
    # public runners") and implements evaluators ("We also implemented
    # our own evaluators") — all first-person research conduct about
    # the authors' own work, in the same voice the essay-form
    # extension already covers. "Use" stays out: "we use X" is also
    # how a news outlet talks about a tool.
    # Gaps build 2026-12-06 (G4, Dec 5 run 36): the HF primary's
    # "We collaborated with the Qwen Team" is the same class — joint
    # research conduct about the authors' own work. Detection only:
    # it does not move the verdict (the hosted-ownership cap still
    # holds the HF blog at 0.60), it only stops the voice from
    # reading as absent.
    r"|present|adapt(?:ed|ing)?|implement(?:ed|ing)?|collaborat(?:e|es|ed|ing)?)\b"
    r"|"
    r"\bour\s+(?:study|trial|research|experiment|cohort|measurements?|datasets?)\b",
    re.I,
)


# Recognized outlet/journal names (v1.8.10b-first-party-rc10c, item 2):
# publications that are lowercase-styled in prose, so "reported in
# <name>" is secondary reporting even though the token is lowercase.
# A token here still vetoes; anything else lowercase and
# non-determiner after "reported in" keeps the harness exemption.
# Deliberately small — only names that actually appear lowercase in
# benchmark/reporting prose. "cell" is NOT here: "reported in cell"
# is as often cell biology as the journal, and the veto is the safe
# direction only when the outlet reading is the plausible one.
_REPORTED_OUTLET_NAMES = frozenset({
    "reuters", "nature", "science", "ap", "afp", "bloomberg", "axios",
    "politico", "wired", "verge", "forbes", "fortune", "guardian",
    "economist", "bbc", "wsj", "nytimes", "ft", "thehill", "huffpost",
    "vice", "vox", "slate", "atlantic", "newyorker", "lancet", "jama",
})


# Adjectival "reported" (RC11, D1): "the highest reported scores"
# is the publisher describing its own numbers. The exemption needs
# both a determiner/adjective before and a scores noun after.
_REPORTED_ADJECTIVE_PREV = frozenset({
    "the", "a", "an", "our", "their", "its", "these", "those",
    "highest", "best", "latest", "top", "overall", "all",
})
_REPORTED_ADJECTIVE_NOUNS = frozenset({
    "scores", "score", "results", "figures", "numbers", "findings",
    "performance",
})


def _reported_cue_present(text: str) -> bool:
    """True when 'reported' appears as a genuine secondary-reporting
    cue — the document reporting on somebody else's news.

    v1.8.10b (RC10b, run-26 gap 1): the bare word-boundary check
    vetoed first-person methodology text. "We report upstream or
    self-reported scores" is the publisher describing its own
    methods, not reporting on a third party, and "Other models are
    reported in mini-swe-agent" names the harness the scores were
    reported in, not a publication. Four methodology frames are
    exempt, and only those four:

    - "self-reported" — the score was reported by its own subject
      (provenance language, never the document reporting on a
      third party);
    - "we report(ed)" — first-person reporting of the authors' own
      work (authorship voice, the same voice the research-conduct
      regex already treats as evidence);
    - "reported <scores|results|...>" — adjectival "reported" on the
      document's own scores ("the highest reported scores"): a
      determiner/adjective before and a scores noun after, so a
      subject reporting verb ("the company reported record sales")
      still vetoes;
    - "reported in <lowercase tool>" — a harness/tool reference
      ("reported in mini-swe-agent"). The token after "in" must be
      lowercase and not a determiner: "reported in The Times" /
      "reported in the paper" still veto, as does any other
      "reported" (a subject reporting verb, e.g. "the company
      reported record sales", or a passive citation).
      v1.8.10b-first-party-rc10c (item 2): the lowercase rule
      over-exempts — some publications are lowercase-styled, so
      "reported in reuters" / "reported in nature" wrongly exempted
      and the Cognition primary kept its anchor on a secondary
      report. A recognized outlet name after "in" still vetoes, even
      lowercase (see _REPORTED_OUTLET_NAMES). And the old docstring
      example "reported in the Devin CLI" was wrong: the code vetoes
      determined forms ("reported in the ..."), and the docstring
      now says so instead of claiming the exemption.
    """
    low = text.lower()
    for m in re.finditer(r"\breported\b", low):
        start = m.start()
        if start >= 5 and low[start - 5:start] == "self-":
            continue
        before = low[max(0, start - 20):start]
        if re.search(r"\bwe\s+(?:have\s+)?$", before):
            continue
        after = text[m.end():m.end() + 40]
        # RC11 (D1, run-28): "reported" as an adjective on the
        # document's own scores ("the highest reported scores",
        # "our reported results") is the publisher describing its own
        # numbers, not reporting on a third party. The exemption
        # needs both halves: a determiner/adjective before ("highest",
        # "the", "our" — never a subject noun, so "the company
        # reported record sales" and "Acme reported earnings" still
        # veto) and a scores noun after. Anything else vetoes.
        _prev = re.findall(r"[a-z]+", before)
        _nxt = re.match(r"\s+([A-Za-z]+)", after)
        if (_prev and _prev[-1] in _REPORTED_ADJECTIVE_PREV
                and _nxt and _nxt.group(1).lower() in _REPORTED_ADJECTIVE_NOUNS):
            continue
        am = re.match(r"\s+in\s+([A-Za-z][\w\-]*)", after)
        if am and am.group(1)[0].islower() \
                and am.group(1).lower() not in ("the", "a", "an") \
                and am.group(1).lower() not in _REPORTED_OUTLET_NAMES:
            continue
        return True
    return False


def _cue_in_text(cue: str, low: str) -> bool:
    """Word-boundary match for a reporting/attribution cue (v1.8.7, B1).

    The veto's SCOPE is unchanged — any cue anywhere in the text still
    vetoes the exemption for the whole doc — only the mechanism moves
    from substring `in` to word-boundary regex, so a word merely
    containing a cue (e.g. an outlet name) cannot trip it.
    """
    return re.search(r"\b" + re.escape(cue) + r"\b", low) is not None


def _secondary_cue_present(cue: str, text: str, low: str) -> bool:
    """True when a secondary-reporting cue fires. The "reported" cue
    goes through the methodology-frame exemptions in
    _reported_cue_present; "according to" goes through the
    self-quotation check below (RC11, D1); the other cues keep the
    plain word-boundary check."""
    if cue == "reported":
        return _reported_cue_present(text)
    if cue == "according to":
        return _according_to_fires(text, low)
    return _cue_in_text(cue, low)


# Self-quotation (RC11, D1): the reporting-verb guardrail is
# custody-blind — it fires on attribution language even when the
# attribution is the source quoting itself (run-27: a press release
# quoting its own CEO, "According to Li ..."; run-28: a technical
# report's own "reported scores"). Custody gates the language layer,
# not the other way round: a cue whose attributed party IS the source
# itself does not fire as secondary reporting.
def _self_quotation_targets(text: str) -> set:
    """Names that count as "the source itself" for attribution:
    the claimed publisher org (full slug + first token) and officers
    the text identifies as the org's own ("William Li, Founder,
    Chairman, and CEO of NIO" -> "william li" + "li"). An officer
    counts only when the role phrase ties to the claimed org (or
    "the Company"), so a secondary article's "CEO of Acme" does not
    make Acme's CEO "self" for a document that is not Acme's."""
    targets: set = set()
    orgs = [o for o in (_header_claimed_org(text), _extract_claimed_org(text)) if o]
    for org in orgs:
        targets.add(org)
        first = org.split()[0]
        if len(first) >= 3 and first not in ("the", "a", "an"):
            targets.add(first)
    org_first = orgs[0].split()[0] if orgs else ""
    # "Name, <role words> [of <org>]" — the role must name the org.
    for m in re.finditer(r"([A-Z][a-z]+ [A-Z][a-z]+),\s*[^.\n]{0,120}", text):
        span = m.group(0)
        if not re.search(
                r"\b(?:Founder|Chairman|CEO|Chief Executive|President|CFO|CTO|Senior Vice President|Head of)\b",
                span):
            continue
        low_span = span.lower()
        if org_first and org_first.lower() not in low_span \
                and "the company" not in low_span and "our " not in low_span:
            continue
        name = m.group(1).lower()
        targets.add(name)
        targets.add(name.split()[-1])
    # Role-first: "NIO CFO and Head of NIO Power Stanley Qu" — the
    # org must appear just before the name.
    for m in re.finditer(
            r"\b(?:CFO|CEO|Founder|Chairman|President|CTO)\b[^.\n]{0,60}?"
            r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", text):
        before = text[max(0, m.start() - 10):m.start() + 60].lower()
        if org_first and org_first.lower() in before:
            name = m.group(1).lower()
            targets.add(name)
            targets.add(name.split()[-1])
    return targets


def _attribution_names_self(after: str, targets: set) -> bool:
    """Does the text just after "according to" name the source
    itself — its org, one of its officers, or a generic self-role
    ("the company", "our CEO")?"""
    a = after.strip(" \t\"'“”").lower()
    if re.match(
            r"(?:the\s+company|our\s+(?:ceo|founder|chairman|chief|president)"
            r"|its\s+(?:ceo|founder|chairman)"
            r"|the\s+(?:founder|chairman|chief executive|ceo|president))\b", a):
        return True
    for t in targets:
        if " " in t and a.startswith(t):
            return True
    words = re.findall(r"[a-z][a-z0-9_.-]*", a)
    return bool(words) and words[0] in targets


def _according_to_fires(text: str, low: str) -> bool:
    """True when some "according to" occurrence attributes to a party
    other than the source itself. A document quoting only its own
    CEO / org / report does not fire this cue at all."""
    targets = _self_quotation_targets(text)
    found = False
    for m in re.finditer(r"\baccording to\b", low):
        found = True
        if not _attribution_names_self(low[m.end():m.end() + 60], targets):
            return True
    return False


# A self-role tail before a "says"/"said" verb: the attribution is
# the source speaking about itself ("we said", "our CEO said", "the
# company said"), not reporting on a third party.
_SAYS_SELF_TAIL_RE = re.compile(
    r"(?:\bwe\b|\bour\s+(?:ceo|founder|chairman|chief|president|team|researchers?)\b"
    r"|\bthe\s+company\b|\bits\s+(?:ceo|founder|chairman)\b"
    r"|\bthe\s+(?:founder|chairman|chief executive|ceo|president)\b)\s*[,;:]?\s*$",
    re.I,
)


def _says_cue_fires(text: str, low: str) -> bool:
    """True when some "X says/said" occurrence attributes to a named
    third party. Gaps build 2026-12-08 (run-39 gap 9): "Cohere says"
    is the only attribution verb in the ChainAIWire secondary, and
    the cue list ("reported", "according to", "sources said") never
    sees it, so the doc infers "unknown" against a declared
    secondary. The attributed party sits BEFORE the verb, so the
    check reads backwards: the trailing run of capitalized words
    before "says"/"said" must name someone other than the source
    itself. A lowercase subject ("we said", "the report says",
    "the company said") never fires — the safe direction, since a
    primary quoting its own people must not read as secondary
    reporting; a named third party ("Cohere says" in a
    ChainAIWire article) does."""
    targets = _self_quotation_targets(text)
    for m in re.finditer(r"\b(?:says|said)\b", low):
        before = text[max(0, m.start() - 60):m.start()]
        if _SAYS_SELF_TAIL_RE.search(before):
            continue
        run = re.search(
            r"([A-Z][A-Za-z0-9_-]*(?:[ \t]+[A-Z][A-Za-z0-9_-]*)?)\s*[,;:]?\s*$",
            before)
        if not run:
            continue
        if any(t in targets for t in run.group(1).lower().split()):
            continue
        return True
    return False


# A reference to another publisher's announcement ("Detailed on the
# News From Google blog", "per Google's post"): the document
# attributes the news to somebody else's publication, so it is
# reporting on the announcement, not making it. The publication
# name must be capitalized words — a named publication, not "the
# company blog" prose — and the verb is a reporting verb, never a
# bare launch verb: a third-person press release ("Google has
# officially launched ...") is still a primary, so "has launched"
# on its own is NOT a cue here.
_ANNOUNCEMENT_REFERENCE_RE = re.compile(
    r"\b(?:[Dd]etailed|[Aa]nnounced|[Dd]escribed|[Cc]overed|"
    r"[Rr]eported|[Pp]ublished|[Oo]utlined)\s+"
    r"(?:on|in)\s+(?:the\s+)?"
    r"((?:[A-Z][A-Za-z0-9'&.-]*\s+){1,4}?)"
    r"(?:blog|post|announcement)\b",
)
_PER_PUBLICATION_POST_RE = re.compile(
    r"\b[Pp]er\s+([A-Z][A-Za-z0-9'&.-]*)(?:'s)?\s+(?:post|blog|announcement)\b",
)


def _announcement_reference_fires(text: str, low: str) -> bool:
    """True when some announcement-reference occurrence attributes
    the news to a publication other than the source itself. Gaps
    build 2026-12-10 (run-40 gap: Chrome Unboxed infers "unknown"
    against a declared secondary): its only attribution is
    "Detailed on the News From Google blog" — no "reported" /
    "according to" / "says" cue fires, so the inference abstains.
    The self-exemption mirrors _according_to_fires: the named
    publication is compared against the feed header's declared
    publisher ("Chrome Unboxed" vs "News From Google" — no
    overlap, fires; a Google post saying "Detailed on the Google
    blog" names itself and does not fire). The header org is the
    only exemption source — the text-mined claimed org would
    suppress the cue wrongly (Chrome Unboxed's body names Google
    as the news subject, not as its own publisher). With no feed
    header, there is nothing to exempt against and the cue fires:
    secondary is the safe default for an article-form document."""
    header_org = _header_claimed_org(text)
    own_tokens = set(header_org.split()) if header_org else set()
    for m in _ANNOUNCEMENT_REFERENCE_RE.finditer(text):
        pub_tokens = set(m.group(1).lower().split())
        if own_tokens and pub_tokens & own_tokens:
            continue
        return True
    for m in _PER_PUBLICATION_POST_RE.finditer(text):
        if own_tokens and m.group(1).lower() in own_tokens:
            continue
        return True
    return False


def _attribution_cue_fires(cue: str, text: str, low: str) -> bool:
    """True when a third-party-attribution cue actually attributes to
    someone else. "According to" is self-aware (RC11, D1, run-27):
    a primary quoting its own CEO ("According to Li, automobiles
    ...") does not fire; the other cues are plain substring checks."""
    if cue == "according to":
        return _according_to_fires(text, low)
    return _cue_in_text(cue, low)


def _first_person_research(text: str) -> Tuple[bool, str]:
    """Return (fires, reason) for first-person research-conduct voice.

    Fires only when the authors speak in the first person about work
    they themselves did, AND no cue attributes the work to another
    party. The reason names the deciding evidence so a downgrade flag
    can explain itself instead of citing vague "cues in text and URL".
    """
    low = text.lower()
    for cue in _THIRD_PARTY_ATTRIBUTION_CUES:
        if _attribution_cue_fires(cue, text, low):
            return False, f"third-party attribution cue present ({cue!r})"
    for cue in _SECONDARY_REPORTING_CUES:
        if _secondary_cue_present(cue, text, low):
            return False, f"secondary-reporting cue present ({cue!r})"
    # RC11 (D1/E1): announcement voice inside double quotes is a
    # quotation, not the publisher's own voice — a secondary article
    # quoting the vendor's "Today we release ..." must not inherit
    # the vendor's announcement voice (run-28 Chain). The vetoes
    # above still run on the full text.
    if _RESEARCH_CONDUCT_RE.search(_strip_quoted_spans(text)):
        return True, "first-person research-conduct voice about the authors' own work"
    return False, "no first-person research-conduct voice found"


def _first_party_announcement(text: str) -> Tuple[bool, str]:
    """Return (fires, reason) for the first-party announcement exemption.

    Fires only when the publisher speaks in the first person about its
    OWN action or policy AND no cue attributes the main claim to another
    party. The reason names the deciding evidence so a downgrade flag
    can explain itself instead of citing vague "cues in text and URL".
    """
    low = text.lower()
    for cue in _THIRD_PARTY_ATTRIBUTION_CUES:
        if _attribution_cue_fires(cue, text, low):
            return False, f"third-party attribution cue present ({cue!r})"
    for cue in _SECONDARY_REPORTING_CUES:
        if _secondary_cue_present(cue, text, low):
            return False, f"secondary-reporting cue present ({cue!r})"
    # RC11 (D1/E1): see _first_person_research — quoted announcement
    # voice is a quotation, not the publisher's own voice.
    if _ANNOUNCEMENT_RE.search(_strip_quoted_spans(text)):
        return True, "first-person announcement voice about the publisher's own action"
    return False, "no first-person announcement voice found"


def _own_domain_exemption(text: str, source_url: str = "") -> Tuple[bool, str]:
    """Own-domain corroboration for a declared high-trust type (v1.8.8
    r2, run-17 gap 2): the feed header's declared publisher matches
    the source URL's own domain. The Qwen primary feed is a
    third-person summary of the vendor's own blog post, hosted on
    qwen.ai — the summary's voice is the pipeline's, not the source's,
    and the domain corroborates the declaration. The same vetoes as
    the announcement exemption apply (a third-party attribution or
    secondary-reporting cue anywhere in the text voids it), and it
    does NOT grant anchor status — it only stops the genre downgrade.
    The match is exact on the org's first slug token ("Qwen Team" ↔
    qwen.ai); a slug that merely contains the label never matches.
    A namespace match is a consistency check between two
    caller-supplied values, never verified ownership (see Q2b) — so
    this exemption holds the declared type, it never upgrades an
    inferred one.
    Returns (fires, reason)."""
    if not source_url:
        return False, "no source URL: own-domain check cannot run"
    org = _header_claimed_org(text)
    if not org:
        # RC11 (D1, run-27): the publisher may be declared only in
        # the caller-supplied source_name, with no feed header in the
        # text at all (the NIO release's first line is its title).
        # The text-mined authorship org is the fallback — the same
        # vetoes and the exact domain-label match below still apply.
        org = _extract_claimed_org(text)
    if not org:
        return False, "no feed-declared publisher in the text header"
    low = text.lower()
    for cue in _THIRD_PARTY_ATTRIBUTION_CUES:
        if _attribution_cue_fires(cue, text, low):
            return False, f"third-party attribution cue present ({cue!r})"
    for cue in _SECONDARY_REPORTING_CUES:
        if _secondary_cue_present(cue, text, low):
            return False, f"secondary-reporting cue present ({cue!r})"
    host = urlparse(source_url).netloc.lower()
    labels = host.split(".")
    if len(labels) >= 3 and labels[-2] in _SECOND_LEVEL_SUFFIXES:
        domain_label = labels[-3]
    elif len(labels) >= 2:
        domain_label = labels[-2]
    else:
        return False, f"source URL host {host!r} has no registrable-domain label"
    first_token = org.split()[0] if org.split() else ""
    # v1.8.9: brand-TLD host (blog.google) — the registrable domain
    # is the last label itself ("google"); labels[-2] is a subdomain
    # ("blog"), so the match below would compare the org against the
    # wrong label. Only the last label ever equals the org token here,
    # so this narrows nothing: a normal host (google.com) is
    # untouched ("com" never equals an org slug).
    if first_token and labels[-1] == first_token:
        domain_label = labels[-1]
    if first_token and first_token == domain_label:
        return True, (
            f"feed-declared publisher {org!r} matches the source URL's "
            f"own domain ({host})"
        )
    return False, (
        f"feed-declared publisher {org!r} does not match the source "
        f"URL's own domain ({host})"
    )


def _speaks_as_originator(text: str) -> bool:
    """Does the document speak in the originator's own voice — a
    first-party announcement ("We're introducing ...") or first-person
    research conduct ("we measured ...")? This is the raw voice,
    WITHOUT the secondary-reporting veto that _first_party_announcement()
    / _first_person_research() apply: the veto is a custody decision
    (whether the doc can serve as a primary source — and the Nov 7
    genuine primaries stay downgraded on it, per P3), while this is a
    wording decision (whether asking "what evidence would establish
    that this publisher originated the claim" is the wrong question to
    ask a document that already speaks as the originator). A side
    detail ("previously reported") can trigger the custody veto
    without changing whose voice the document speaks in."""
    return bool(_ANNOUNCEMENT_RE.search(text) or _RESEARCH_CONDUCT_RE.search(text))


def _has_first_party_primary_evidence(text: str, source_url: str = "") -> bool:
    """Positive first-party evidence for an inferred PRIMARY type.

    An inferred primary is an upgrade: it must be earned, not assumed
    from passing evidence-marker mentions (Arch review 2026-11-04,
    Dealroom case). Evidence is one of: first-party announcement voice;
    first-person research-conduct voice; an academic/institutional host
    (matched exactly or as a subdomain — v1.8.4, substring matching
    let "stanford.edu.attacker.com" count as Stanford); or a hosted
    release artifact whose ownership is independently established by
    trusted evidence (Arch objection 2026-11-05, v1.8.2: a candidate
    whose ownership is not established does NOT count as first-party
    evidence; Arch notes 2026-11-06, v1.8.3: a namespace match alone
    does not count either — no trusted verification mechanism is
    available to this system yet, so the hosted path is currently
    unreachable).

    v1.8.4 (Arch review 2026-11-06): a quoted DOI and in-text mentions
    of arxiv.org / sec.gov / EDGAR are NO LONGER evidence here. A DOI
    proves the cited work exists; it does not prove this document
    authored it — a blog summary quoting somebody else's DOI anchored
    as a primary source (use_as_anchor) on the DOI alone. Likewise a
    document merely mentioning EDGAR or arxiv.org is reporting on a
    source, not being one. What replaces the DOI is first-person
    research conduct: the authors saying what THEY did. A citation
    suggests the document is ABOUT primary research; only the authors'
    own voice (or a verified host) suggests the document IS it.
    """
    if _first_party_announcement(text)[0]:
        return True
    if _first_person_research(text)[0]:
        return True
    if _hosted_release_artifact(text, source_url)[0]:
        return True
    host = urlparse(source_url).netloc.lower() if source_url else ""
    if any(_host_is_or_subdomain(host, h) for h in ACADEMIC_HOSTS):
        return True
    if any(host.endswith(d) for d in INSTITUTIONAL_DOMAINS):
        return True
    return False


# Hosted release artifacts — v1.8.3 (Arch notes 2026-11-06): THREE
# SEPARATE questions, because a document must not certify itself merely
# by looking sufficiently official, and a namespace match is not proof
# of verified organizational control. The v1.8.1 implementation mixed
# them; v1.8.2 separated candidacy from ownership but let a platform
# namespace match count as independently verified ownership. Arch's
# correction: a matching namespace is stronger evidence than the
# document merely saying it belongs to an org, but someone can
# register a plausible org name without being authorized to represent
# it — and the source URL itself is caller-supplied, so comparing it
# against the text does not independently authenticate the document.
#
# Q1 — CANDIDATE: does the document BEHAVE like a first-party release
# artifact? Document-internal signals only: an authorship construction
# naming an org as releaser/author, plus release metadata and/or an
# official-looking link inside the text. The claimed org is read OUT
# OF THE TEXT, never taken from the URL — the URL answers Q2, not Q1.
# A candidate is NOT a verified primary; it is a first-party claim
# awaiting independent corroboration.
#
# Q2a — NAMESPACE MATCH: does the hosting location match the claimed
# identity? A hosting-context fact, recorded independently of
# ownership: (a) platform namespace — the source URL is on a known
# artifact host (huggingface.co, github.com, gitlab.com) and its first
# path segment IS the claimed org slug; (b) own-domain hosting — the
# source URL's host is the claimed org's own domain, where "own
# domain" means the org slug is the registrable-domain label (the
# label immediately before the TLD, or before a known second-level
# public suffix such as .co.uk). An org-name match inside an arbitrary
# hostname (baidu.huggingface.co.evil, huggingface.co.attacker.com)
# is NOT a namespace match. This fact is worth recording — it is
# stronger than a bare claim — but it verifies nothing on its own.
#
# Q2b — OWNERSHIP VERIFIED: does INDEPENDENT evidence establish that
# the claimed publisher controls the artifact? Trusted channels only:
# a verified org association (e.g. a platform's verified-org badge,
# via a registry) or a trusted official link pointing to the specific
# artifact from a trustworthy retrieval record. NEITHER channel exists
# in this system: no verified-org registry is available, and every
# source URL the Sieve sees was supplied by the API caller alongside
# the text — there is no authenticated retrieval record, so a namespace
# match on a caller-supplied URL is a consistency check between two
# caller-supplied values, not independent authentication. Until a
# trusted mechanism exists, ownership is NEVER "verified" here; a
# namespace match yields namespace_matched=true with ownership
# "candidate_uncertain". The "verified" value stays in the enum for
# the day a trusted channel lands — it is a reserved slot, not a
# reachable state, and the code says so rather than pretending.
#
# If Q1 holds and Q2b does not, the document is preserved as a
# candidate primary source with uncertain ownership — never promoted
# to verified primary, never allowed to anchor. A namespace squatter
# (an attacker who controls an org namespace named after a real
# company) is likewise out of scope for this pass; the namespace
# check is the independent signal available here, and its limits are
# stated, not hidden.
_ARTIFACT_HOSTS = ("huggingface.co", "github.com", "gitlab.com")
# Gaps build 2026-12-06 (G4): first path segments on an artifact host
# that name a platform section, not an org namespace ("blog" on
# huggingface.co/blog/...). Deliberately small — only sections that
# actually appear in feeds.
_PLATFORM_SECTION_SEGMENTS = frozenset({"blog", "docs", "papers"})
_RELEASE_METADATA_MARKERS = (
    "model card", "license", "release", "version", "parameters",
    "pre-train", "pretrain", "checkpoint", "weights",
)

_ORG_STOPWORDS = {
    "the", "our", "this", "that", "these", "those", "a", "an", "and",
    "by", "for", "with", "its", "their", "his", "her", "your", "my",
    "one", "two", "first", "last", "new", "all", "any",
    # Pronouns (v1.8.6, P1): "We're introducing ..." must never mint
    # "we" as an org.
    "we", "us", "it", "they", "he", "she",
    # Determiners (RC11, C2): "Previous healthcare release" must
    # never mint "previous" as an org via the loose release-verb
    # pattern.
    "previous", "following",
    # Discourse openers (RC11, C2): sentence-initial "If AI ...",
    # "When AI ...", "Today AI ..." trip the "X AI" construction
    # ("If" + "AI") — none of these is ever an org name.
    "if", "when", "while", "as", "after", "before", "during", "since",
    "because", "although", "however", "today", "now", "then", "thus",
    "also",
}

# Pipeline feed-artifact lines (RC11, C2): the pipeline's own
# header lines ("Published:", "Fetched ...", "Source:", "URL:",
# "Length:", "Author:") are pipeline artifacts, never source
# content. They must never feed org inference or the hosted-artifact
# check — the run-30 model card's "Published: repository created
# 2026-11-19; family announcement ..." line was read as publisher
# org "published" by the loose release-verb pattern. The
# publisher-declaring headers ("PRIMARY SOURCE — X", "Source: X —")
# are NOT in this set: _header_claimed_org reads those on the raw
# text, and they are the feed's declaration, not an artifact line.
_FEED_ARTIFACT_LINE_RE = re.compile(
    r"^(?:Published|Fetched|URL|Length|Author|Source)\s*:", re.I)


def _strip_feed_artifact_lines(text: str) -> str:
    """Drop pipeline feed-artifact lines from text used for
    text-mined org inference."""
    return "\n".join(
        ln for ln in text.splitlines()
        if not _FEED_ARTIFACT_LINE_RE.match(ln.strip()))


def _strip_quoted_spans(text: str) -> str:
    """Drop double-quoted spans: a quoted cited source is a phrase
    inside the document, not the publisher's own voice (v1.8.7, B1)."""
    return re.sub(r'"[^"\n]{0,200}"|“[^”\n]{0,200}”', " ", text)


# Pipeline feed labels are not publisher names (v1.8.6, P1): the Nov 8
# run mistook the feed header "PRIMARY SOURCE — Google ADK ..." for a
# publisher org ("primary") via the loose release-verb pattern. These
# labels are reserved and can never be minted as an org, in any
# construction.
_RESERVED_ORG_LABELS = {
    "primary", "secondary", "tertiary", "coverage", "companion", "source",
}

# RC11 (C1, runs 27-30): one org-name tokenizer shared by the feed
# header and the caller-declared source_name, so a publisher name
# parses the same way whichever declaration carries it. The old
# token class only accepted Titlecase words, so it broke on:
# - parenthetical names: "Today for AI (QbitAI)" (the paren wins
#   unless it is a handle: "Liquid AI (@liquidai)" keeps "Liquid AI");
# - multi-word orgs with a lowercase tail: "Sber GigaChat team";
# - camelCase tokens: "inclusionAI";
# - dotted lowercase names: "alfw.ai";
# - connector words: "Today for AI", "Sulat AI & Tech News".
# A token counts as an org token when it starts uppercase, carries
# an internal capital (camelCase), or is a dotted domain-style name.
# Lowercase connectors ("for", "of", "and", "the", "&") join two org
# tokens without counting toward the four-word cap, and a trailing
# lowercase org word ("team", "labs", "group", "media", "news",
# "wire") is kept when a separator, paren, or end follows. A
# trailing all-caps token stops the capture ("Google ADK" — ADK is
# the product) except for the generic suffix "AI" ("Today for AI").
_ORG_CONNECTOR_WORDS = {"for", "of", "and", "the", "&"}
_ORG_TRAILING_WORDS = {"team", "labs", "lab", "group", "media", "news", "wire"}
_ORG_ALLCAPS_CONTINUATIONS = {"AI"}
_ORG_MAX_WORDS = 4


def _org_token_clean(tok: str) -> str:
    """The org-name part of a raw token: cut a namespace suffix
    ("inclusionAI/LingSante-3.1-flash" -> "inclusionAI") and strip
    trailing sentence punctuation."""
    return tok.split("/")[0].rstrip(".,;:")


def _is_org_token(tok: str) -> bool:
    tok = _org_token_clean(tok)
    if len(tok) < 2 or tok.lower() in _RESERVED_ORG_LABELS:
        return False
    # Gaps build 2026-12-06 (C2): a token opening with a quote is a
    # quoted title, never an org name — the comma+quote header form
    # ("# Secondary: af.net, \"Alibaba Releases ...\"") used to extend
    # the org through the title ("af.net \"alibaba releases ...\"")
    # because the quote's inner capital passed the camelCase test.
    if tok[0] in ("\"", "“", "‘", "'"):
        return False
    if tok[0].isupper():
        return True
    if any(c.isupper() for c in tok[1:]):
        return True
    if "." in tok and tok.split(".")[0].isalpha():
        return True
    return False


def _parse_org_prefix(segment: str) -> Tuple[str, int]:
    """Parse a publisher org name from the start of `segment`.

    Returns (lowercased org slug, end index just past the org and any
    parenthetical that follows it), or ("", 0) when no org parses.
    A parenthetical "(Y)" replaces the org with Y unless Y is a
    handle ("@..."), in which case the org before the paren stands.
    """
    seg = segment.strip()
    if not seg:
        return "", 0
    # An org name is single-line: never continue onto the next line
    # (a header's org followed by body text on the next line is not
    # a two-word org — "COVERAGE — TechTimes\nAnthropic ..." is
    # "techtimes", not "techtimes anthropic").
    seg = seg.split("\n", 1)[0].strip()
    # Tokens are words or parenthetical groups, with their spans.
    parts = [(m.group(0), m.start(), m.end())
             for m in re.finditer(r"\([^)]*\)|[^\s()]+", seg)]
    if not parts:
        return "", 0
    words: List[str] = []
    end = 0
    idx = 0
    first = _org_token_clean(parts[0][0])
    if parts[0][0].startswith("(") or not _is_org_token(parts[0][0]):
        return "", 0
    words.append(first)
    end = parts[0][2]
    idx = 1
    while idx < len(parts):
        tok, _s, e = parts[idx]
        if tok.startswith("("):
            break
        clean = _org_token_clean(tok)
        low = clean.lower()
        if low in _ORG_CONNECTOR_WORDS:
            # A connector joins only when an org token follows it.
            if idx + 1 < len(parts) and _is_org_token(parts[idx + 1][0]):
                words.append(low)
                end = e
                idx += 1
                continue
            break
        if low in _ORG_TRAILING_WORDS and not clean[:1].isupper():
            # A lowercase org word ("team") is kept when the org ends
            # here (separator, paren, or end) or another org token
            # follows; otherwise it is prose, not a name.
            nxt = parts[idx + 1][0] if idx + 1 < len(parts) else ""
            if (not nxt or nxt.startswith("(")
                    or _is_org_token(nxt) or nxt in ("—", "-", "–")):
                words.append(low)
                end = e
                idx += 1
                continue
            break
        if clean.isupper() and len(clean) > 1:
            if clean in _ORG_ALLCAPS_CONTINUATIONS:
                words.append(low)
                end = e
                idx += 1
                continue
            break
        if not _is_org_token(tok):
            break
        if sum(1 for w in words if w not in _ORG_CONNECTOR_WORDS) >= _ORG_MAX_WORDS:
            break
        words.append(clean)
        end = e
        idx += 1
    # Optional parenthetical: "(Y)" replaces the org with Y unless Y
    # is a handle ("@liquidai") — then the org before it stands.
    if idx < len(parts) and parts[idx][0].startswith("("):
        inner = parts[idx][0][1:-1].strip()
        # A handle parenthetical is part of the org segment even
        # though it does not replace the org — consume it so the
        # separator check after the org still sees the " — ".
        end = parts[idx][2]
        if inner.startswith("@"):
            pass
        elif inner:
            inner_words = inner.split()
            if all(_is_org_token(w) for w in inner_words) \
                    and len(inner_words) <= _ORG_MAX_WORDS:
                words = [_org_token_clean(w) for w in inner_words]
                end = parts[idx][2]
    org = " ".join(w.rstrip(".") for w in words).lower()
    if not org or org.split()[0] in _RESERVED_ORG_LABELS:
        return "", 0
    return org, end


# The pipeline feed header names the publisher the feed says published
# the document ("PRIMARY SOURCE — OpenAI, ..."). This is the feed's
# declaration, not a verification. v1.8.7, B1: multi-word names are
# preserved whole ("Thinking Machines Lab", "AI Weekly", "The
# Information") instead of truncating to the first token. v1.8.8,
# Fix 2: the pipeline's other header form, "Source: <Org> — <Title>".
# v1.8.10 (RC10): dotted publisher names ("Z.ai") and the run-24 feed
# form "# Source N — PRIMARY: <Org>". RC11 (C1): the org itself is
# parsed by _parse_org_prefix (parentheticals, multi-word names,
# camelCase, dotted names) — the label prefix stays required, so a
# bare line starting with a capitalized word is not a header.
# Gaps build 2026-12-06 (C2, Dec 5/6 runs): the pipeline's current
# header form, "# Primary: <Org> — <Title>" / "# Secondary: <Org>,
# <Title>", was not accepted at all — the bare-label alternative needs
# a line start, and the "#" blocks it. The "#"-label alternative below
# accepts it. The match is case-insensitive: the pipeline writes its
# labels Titlecase ("# Primary:", "# Secondary:") while older feeds
# use capitals ("PRIMARY SOURCE — ..."). "# Primary paper: <Authors>
# — ..." deliberately does NOT match: it names the author list, not a
# publisher, and an author surname must never become the claimed
# publisher (arXiv papers are declared caller-side as source_name
# "arXiv — <Title>").
_HEADER_LABEL_RE = re.compile(
    r"^(?:"
    r"#\s*Source\s*\d+\s*[—\-]\s*(?:(?:PRIMARY(?:\s+SOURCE|\s+COMPANION)?|SECONDARY(?:\s+SOURCE)?|TERTIARY(?:\s+SOURCE)?|COVERAGE)\s*[—\-:]\s*)?"
    r"|"
    r"#\s*(?:PRIMARY(?:\s+SOURCE|\s+COMPANION)?|SECONDARY(?:\s+SOURCE)?|TERTIARY(?:\s+SOURCE)?|COVERAGE)\s*[—\-:]\s*"
    r"|"
    r"(?:PRIMARY(?:\s+SOURCE|\s+COMPANION)?|SECONDARY(?:\s+SOURCE)?|TERTIARY(?:\s+SOURCE)?|COVERAGE)\s*[—\-:]\s*"
    r"|"
    r"[Ss]ource:\s*"
    r")",
    re.M | re.I,
)

# Release/authorship verbs, for the "by X" byline gate (v1.8.6, P1).
_RELEASE_VERB_RE = re.compile(
    r"\b(?:releas|announc|introduc|present|publish|launch|author|writ|post|report)\w*\b",
    re.I,
)

# A capitalized token carrying a digit ("GPT-6", "GPT-5.6") — a model
# token, not a publisher name (v1.8.6, P1).
_MODEL_TOKEN_RE = re.compile(r"([A-Za-z][A-Za-z0-9._-]*)\s*$")


def _header_claimed_org(text: str) -> str:
    """The org named in the pipeline feed header, if the text carries
    one. Returns the lowercased slug or "" when no feed header names
    an org. The header is the feed's own declaration of who published
    the document — it says who the feed SAYS published it, never who
    actually controls the artifact.

    Gaps build 2026-12-06 (G2, Dec 5/6 runs): the "[Ss]ource:"
    alternative matches a mid-body figure caption ("Source: Alibaba's
    benchmark chart...", "Source: Crashtral paper, arXiv ...") as if
    it were a feed header. A "Source:" label only counts in the header
    zone (first 600 chars — the same header-zone precedent as the
    X-news-post receipt date at _HEADER_MONTH_DATE_RE). A "Source:"
    match at or past 600 chars is skipped and the search continues.
    """
    for m in _HEADER_LABEL_RE.finditer(text):
        if m.group(0).lower().startswith("source:") and m.start() >= 600:
            continue
        org, _end = _parse_org_prefix(text[m.end():])
        return org
    return ""


def _feed_declared_org(source_name: str) -> str:
    """The publisher the CALLER declares in source_name ("<Publisher> —
    <Title>"). Returns the lowercased slug or "" when source_name names
    no publisher. Requires the " — " / " - " separator before a title:
    a bare name ("Google"), a placeholder ("unknown"), or a fixture
    label ("fixture: ...") declares no publisher and falls through to
    the text header. Reserved feed labels can never be minted as an
    org. RC11 (C1): the org parses via _parse_org_prefix, so
    parenthetical names ("Today for AI (QbitAI)" -> "qbitai", "Liquid
    AI (@liquidai)" -> "liquid ai"), multi-word names ("Sber GigaChat
    team"), camelCase ("inclusionAI") and dotted names ("alfw.ai")
    all parse."""
    if not source_name:
        return ""
    name = source_name.strip()
    if name.lower() in ("unknown",):
        return ""
    org, end = _parse_org_prefix(name)
    if not org:
        return ""
    if not re.match(r"\s*[—\-]\s*\S", name[end:]):
        return ""
    return org


def _mentioned_orgs(text: str) -> List[str]:
    """Every org the document's authorship constructions name, in
    first-mention order, lowercased slugs. These are MENTIONED
    organizations, not the claimed publisher: a word found in the
    body ('cloud', 'antigravity', 'aa') must never become the claimed
    publisher, but it is still worth recording that the document
    mentions it. The same tightenings as _extract_claimed_org apply
    (stopwords, reserved labels, the "by X" byline gate, the model
    token skip on "X's"), so the list never resurrects a misread the
    tightenings exist to kill — it just collects every construction's
    orgs instead of returning one winner."""
    unquoted = _strip_quoted_spans(_strip_feed_artifact_lines(text))
    seen: List[str] = []
    # The loose release-verb construction (index 5) is excluded: it
    # is a last-resort CLAIM heuristic — any capitalized word before a
    # release verb — so enumerating it lists mostly non-orgs
    # ("because", "today", "in"). Patterns 0–4 and the
    # heading-namespace construction (index 6) are authorship
    # constructions with enough structure (Team / Labs / by / X's /
    # Copyright / "# org/..." title) to enumerate as mentioned orgs.
    for idx, pat in enumerate(_CLAIMED_ORG_RES):
        if idx == 5:
            continue
        for m in pat.finditer(unquoted):
            org = m.group(1)
            if len(org) < 2 or org.lower() in _ORG_STOPWORDS:
                continue
            if org.lower() in _RESERVED_ORG_LABELS:
                continue
            if idx == 2 and _by_date(m, unquoted):
                continue
            if idx == 2:
                if m.start() > 600 and not _RELEASE_VERB_RE.search(
                        unquoted[m.end():m.end() + 60]):
                    continue
            if idx == 3:
                prev = _MODEL_TOKEN_RE.search(unquoted[:m.start()])
                if prev:
                    tok = prev.group(1)
                    if tok[0].isupper() and any(c.isdigit() for c in tok):
                        continue
            slug = org.lower()
            if slug not in seen:
                seen.append(slug)
    return seen


def _by_date(match, text):
    month = match.group(1).casefold()
    if month not in ("january", "february", "march", "april", "may", "june", "july",
                     "august", "september", "october", "november", "december"):
        return False
    # RC6: a bare month in the "by X" slot is a date when what follows
    # is a day number, punctuation, end of string — or a line break.
    # "By December" alone on its line, body text following
    # ("By December\n\n<body>"), is the realistic byline shape, not a
    # person. Only spaces/tabs are consumed before the terminator, so
    # a newline stays visible to the match; "By May Chen" still reads
    # as a name (a same-line word follows the month).
    return bool(re.match(r"[ \t]*(?:\d|[,.;:!?]|$|\r\n?|\n)", text[match.end():]))


def _byline_name(text: str) -> Optional[str]:
    """The individual byline when one sits in the byline zone (the
    first ~600 chars), as written. None when the document names no
    byline there — a mid-document "by X" is a mention, not a byline.
    A person's name, not an org slug, so the case is kept.

    Gaps build 2026-12-08 (run-39 gap 7): a byline names a person,
    and a person usually has two names — "By PJ Simon" used to read
    as "PJ" because the shared "by X" construction captures one
    word. The byline has its own pattern (up to two capitalized
    words); the claimed-org construction keeps its single word,
    since an org slug is one token.

    Gaps build 2026-12-10 (run-40/41 byline): the bare "\\b[Bb]y"
    match fired on mid-sentence mentions inside the zone — "Led by
    Neon, Gemini 4 models ..." minted byline "Neon", and
    "Announced December 9 by CEO Sundar Pichai" minted "CEO
    Sundar". A byline is a line-anchored construction, so the match
    is now anchored to a real one: a line starting with "By <Name>",
    or a line starting with "Author:" / "Authors:" <Name> (the
    feeds' own form — "Authors: Bea Alessio, Group Product
    Manager, ...; Nicole Segaran, ..." reads as the first author
    only). Lowercase mid-sentence "by X" never matches. The
    claimed-org "by X" construction (_CLAIMED_ORG_RES) is untouched
    — that is a different field."""
    zone = text[:600]
    candidates = []
    for pat in (_BYLINE_RE, _BYLINE_AUTHOR_RE):
        for m in pat.finditer(zone):
            if not _by_date(m, text):
                candidates.append((m.start(), m.group(1)))
    if not candidates:
        return None
    return min(candidates, key=lambda c: c[0])[1]


# The byline patterns (see _byline_name above): a line starting with
# "By <Name>" with the full name, up to two capitalized words, or a
# line starting with "Author:" / "Authors:" <Name> (first author
# only when several are listed). Both are line-anchored — a
# mid-sentence "by X" is a mention, not a byline.
_BYLINE_RE = re.compile(r"^[ \t]*By\s+([A-Z][A-Za-z0-9_-]{1,30}(?:[ \t]+[A-Z][A-Za-z0-9_-]{1,30})?)\b", re.M)
_BYLINE_AUTHOR_RE = re.compile(r"^[ \t]*Authors?:\s+([A-Z][A-Za-z0-9_-]{1,30}(?:[ \t]+[A-Z][A-Za-z0-9_-]{1,30})?)\b", re.M)

# Authorship constructions that name a releaser/author, in priority
# order. The captured group is the claimed org. Patterns are
# case-sensitive on the captured name (it must start uppercase in the
# text) so lowercase prose ("the team", "by releasing") never mints
# an org. Tried in order: a "Team" construction outranks a looser
# release-verb mention, so "Baidu ERNIE Team" claims Baidu, not
# "Hugging" (which merely precedes "released" in the same header).
# RC11 (C2): patterns 0-1 join words with spaces/tabs only, never a
# newline — the run-28 primary's title line "GigaChat 4: Technical
# Report" used to match across the line break into "Sber GigaChat
# team" and mint "report" as the org. The heading-namespace pattern
# (index 6) reads a model card's own title ("# inclusionAI/...") as
# an authorship construction; it is tried before the loose
# release-verb pattern (index 5) so a card's namespace beats a stray
# verb mention.
_CLAIMED_ORG_RES = [
    # "X Team" with up to two words between ("Baidu ERNIE Team").
    re.compile(r"\b([A-Z][A-Za-z0-9_-]{1,30})(?:[ \t]+[A-Za-z][A-Za-z0-9_-]{1,30}){0,2}[ \t]+[Tt]eam\b"),
    # "X Labs / Research / AI" — up to two preceding capitalized words
    # (v1.8.7, B1), so "Thinking Machines Labs" claims "Thinking
    # Machines", not just "Machines".
    re.compile(r"\b((?:[A-Z][A-Za-z0-9_-]{1,30}[ \t]+){0,2}[A-Z][A-Za-z0-9_-]{1,30})[ \t]+(?:[Ll]abs?|[Rr]esearch|[Aa][Ii])\b"),
    # "by X".
    re.compile(r"\b[Bb]y\s+([A-Z][A-Za-z0-9_-]{1,30})\b"),
    # "X's ...".
    re.compile(r"\b([A-Z][A-Za-z0-9_-]{1,30})'s\b"),
    # "Copyright ... X".
    re.compile(r"[Cc]opyright[^.\n]{0,60}?\b([A-Z][A-Za-z0-9_-]{1,30})\b"),
    # "X ... released/announced/introduced/..." (loosest; last resort).
    re.compile(
        r"\b([A-Z][A-Za-z0-9_-]{1,30})\b[^.!?\n]{0,60}?"
        r"\b(?:[Rr]eleas|[Aa]nnounc|[Ii]ntroduc|[Pp]resent|[Pp]ublish|[Ll]aunch)\w*\b"
    ),
    # Markdown heading namespace ("# inclusionAI/LingSante-3.1-flash"):
    # a release artifact's own title names its namespace.
    re.compile(r"^#{1,6}[ \t]+([A-Za-z][A-Za-z0-9_.-]{1,30})/", re.M),
]


def _extract_claimed_org(text: str) -> str:
    """The org the document itself names as releaser/author. Returns
    the lowercased slug or "" when no construction names one.
    Document-internal by definition: it says who the document CLAIMS
    to be from, never who actually controls the artifact.

    v1.8.6, P1 — source type is not publisher identity. The feed
    header is read first (the pipeline's own declaration of who
    published the document); the text-mined constructions are the
    fallback. Reserved feed labels ("primary", "secondary",
    "coverage", ...) can never be minted as an org, in any
    construction. Two tightenings on the fallback: "by X" counts
    only in the byline zone (first ~600 chars) or when a
    release/authorship verb follows within 60 chars (kills
    "classified by Mozilla" mid-document), and "X's" skips a match
    whose captured word is preceded by a model token ("GPT-6
    Cyber's" must not mint "cyber").
    v1.8.7, B1 — double-quoted spans are stripped before the
    text-mined constructions run: a quoted cited source ("Understanding
    AI") is a phrase inside the document, not the publisher, and must
    never mint an org. The feed header above is read on the unstripped
    text: a caller-declared publisher string ("COVERAGE — TechTimes")
    still mints its org.
    """
    header = _header_claimed_org(text)
    if header:
        return header
    # RC11 (C2): feed-artifact lines ("Published:", "Fetched ...")
    # are stripped before the constructions run, and quoted spans
    # are stripped as before — a quoted cited source is a phrase
    # inside the document, not the publisher.
    unquoted = _strip_quoted_spans(_strip_feed_artifact_lines(text))
    # RC11 (C2): the heading-namespace construction (index 6) is
    # tried before the loose release-verb pattern (index 5), so a
    # model card's own title beats a stray verb mention.
    for idx in (0, 1, 2, 3, 4, 6, 5):
        pat = _CLAIMED_ORG_RES[idx]
        seen: Dict[str, int] = {}
        for m in pat.finditer(unquoted):
            org = m.group(1)
            if len(org) < 2 or org.lower() in _ORG_STOPWORDS:
                continue
            if org.lower() in _RESERVED_ORG_LABELS:
                continue
            if idx == 2 and _by_date(m, unquoted):
                continue
            if idx == 2:
                # "by X": byline zone, or a release/authorship verb
                # follows within 60 chars.
                if m.start() > 600 and not _RELEASE_VERB_RE.search(
                        unquoted[m.end():m.end() + 60]):
                    continue
            if idx == 3:
                # "X's": skip when the captured word is preceded by a
                # model token ("GPT-6 Cyber's" -> "cyber").
                prev = _MODEL_TOKEN_RE.search(unquoted[:m.start()])
                if prev:
                    tok = prev.group(1)
                    if tok[0].isupper() and any(c.isdigit() for c in tok):
                        continue
            if idx == 5 and re.search(r"[a-z]-[a-z]", org):
                # RC11 (C2): a hyphenated adjective ("Real-world ...
                # present") is not an org — the loose pattern's
                # capture must not carry a lowercase-after-hyphen.
                continue
            seen[org.lower()] = seen.get(org.lower(), 0) + 1
        if seen:
            # Most-mentioned org from this construction wins; ties go
            # to the first mentioned (dict preserves insertion order).
            return max(seen.items(), key=lambda kv: kv[1])[0]
    return ""


def _hosted_artifact_candidate(text: str, source_url: str = "") -> Tuple[bool, str, str]:
    """Q1 — does the document behave like a first-party release artifact?

    Returns (candidate, claimed_org, reason). Document-internal signals
    only: the source URL must be on a known artifact host (the doc is a
    hosted artifact at all), the text must name an org as releaser/author
    (an authorship construction, not a bare name match), and the text
    must carry release metadata and/or an official-looking link. None of
    this establishes ownership — that is Q2's job.
    """
    if not source_url:
        return False, "", "no source URL: cannot be a hosted artifact"
    host = urlparse(source_url).netloc.lower()
    if not any(host == h or host.endswith("." + h) for h in _ARTIFACT_HOSTS):
        return False, "", "source URL is not on a known artifact host"
    claimed = _extract_claimed_org(text)
    if not claimed:
        return False, "", "no org named as releaser/author in the text"
    low = _strip_feed_artifact_lines(text).lower()
    # Official-looking link INSIDE the text (document-internal: a doc
    # can link anywhere, so this supports candidacy only).
    official_link = False
    for u in re.findall(r"https?://\S+", text):
        labels = urlparse(u).netloc.lower().split(".")
        if claimed in labels[:-1]:
            official_link = True
            break
    metadata_hits = [m for m in _RELEASE_METADATA_MARKERS if m in low]
    has_metadata = len(metadata_hits) >= 2
    if official_link:
        return True, claimed, (
            f"org {claimed!r} named as releaser/author + official link "
            "to the org's domain in the text"
        )
    if has_metadata:
        return True, claimed, (
            f"org {claimed!r} named as releaser/author + release metadata "
            f"({', '.join(metadata_hits[:4])})"
        )
    return False, claimed, (
        f"org {claimed!r} named as releaser/author but neither an official "
        "link nor release metadata in the text"
    )


# Second-level public suffixes: when the label before the TLD is one
# of these, the registrable-domain label is one further left
# (baidu.co.uk -> "baidu"). Kept small and explicit — this is a
# guardrail against org-name matches inside arbitrary hostnames, not
# a public-suffix list.
_SECOND_LEVEL_SUFFIXES = ("co", "com", "org", "net", "ac", "gov", "edu")


def _hosted_namespace_matched(
    text: str, source_url: str = "", claimed_org: str = ""
) -> Tuple[bool, str]:
    """Q2a — does the HOSTING LOCATION match the claimed identity?

    A hosting-context fact, recorded independently of ownership. Two
    shapes, both exact — a slug that merely contains the org name
    ("baidu-official", "xbaidu") never matches, and an org-name match
    inside an arbitrary hostname ("baidu.huggingface.co.evil",
    "huggingface.co.attacker.com") never matches:
      (a) platform namespace: the source URL is on a known artifact
          host and its first path segment IS the claimed org slug;
      (b) own-domain hosting: the claimed org slug is the
          registrable-domain label of the source URL's host — the
          label immediately before the TLD (acme.com, www.acme.com,
          research.baidu.com), or before a known second-level public
          suffix (baidu.co.uk).
    For artifact hosts the namespace check decides outright, so a doc
    claiming "Hugging Face" under somebody else's namespace cannot
    ride on the huggingface.co host. A match here is stronger than a
    bare claim — and it verifies nothing on its own (see Q2b).
    Returns (matched, reason).
    """
    org = (claimed_org or _extract_claimed_org(text)).lower()
    if not org:
        return False, "no claimed publisher named in the text"
    if not source_url:
        return False, "no source URL: namespace cannot be checked"
    parts = [p for p in urlparse(source_url).path.split("/") if p]
    host = urlparse(source_url).netloc.lower()
    # (a) Platform namespace: the artifact host assigned this org slug.
    if any(host == h or host.endswith("." + h) for h in _ARTIFACT_HOSTS):
        # Gaps build 2026-12-06 (G4, Dec 5 run 36): a platform SECTION
        # as the first path segment ("blog" on huggingface.co/blog/...)
        # is not an org namespace at all — a blog post's host IS the
        # publisher, and calling the section a namespace mismatch
        # misdescribes the hosting. Still no match (a section never
        # matches an org), only the reason changes, so no downstream
        # logic that branches on matched True/False moves. Deliberately
        # small: only sections that actually appear in feeds.
        if parts and parts[0].lower() in _PLATFORM_SECTION_SEGMENTS:
            return False, (
                f"first path segment {parts[0]!r} on {host} is a platform "
                f"section, not an org namespace — namespace check not applicable"
            )
        if parts and parts[0].lower() == org:
            return True, (
                f"source URL namespace {parts[0]!r} on {host} matches "
                f"claimed publisher {org!r}"
            )
        slug = parts[0] if parts else "(no org path segment)"
        return False, (
            f"source URL namespace {slug!r} does not match claimed "
            f"publisher {org!r}"
        )
    # (b) Own-domain hosting: the org slug must be the
    # registrable-domain label — immediately before the TLD, or before
    # a known second-level public suffix. "org in labels" is NOT
    # enough: baidu.huggingface.co.evil carries "baidu" as a label
    # without Baidu owning anything about that hostname.
    labels = host.split(".")
    if len(labels) >= 2 and labels[-2] == org:
        return True, (
            f"source URL host {host} is the claimed publisher's own domain"
        )
    if len(labels) >= 3 and labels[-2] in _SECOND_LEVEL_SUFFIXES and labels[-3] == org:
        return True, (
            f"source URL host {host} is the claimed publisher's own domain"
        )
    return False, (
        f"source URL host {host} neither matches the claimed publisher's "
        "artifact namespace nor its own domain"
    )


def _hosting_namespace(source_url: str) -> str:
    """The hosting namespace of the source URL (v1.8.6, P1/P3): for an
    artifact host, the first path segment (the platform-assigned org
    slug); otherwise the registrable-domain label of the host. A
    location fact, never an identity — it says where the document is
    hosted, not who published it. "" when no URL."""
    if not source_url:
        return ""
    host = urlparse(source_url).netloc.lower()
    parts = [p for p in urlparse(source_url).path.split("/") if p]
    if any(host == h or host.endswith("." + h) for h in _ARTIFACT_HOSTS):
        return parts[0].lower() if parts else ""
    labels = host.split(".")
    if len(labels) >= 3 and labels[-2] in _SECOND_LEVEL_SUFFIXES:
        return labels[-3]
    if len(labels) >= 2:
        return labels[-2]
    return ""


def _hosted_ownership_verified(
    text: str, source_url: str = "", claimed_org: str = ""
) -> Tuple[bool, str]:
    """Q2b — does INDEPENDENT evidence establish that the claimed
    publisher controls the artifact?

    Trusted channels only: (i) a verified org association (a
    platform's verified-org badge, via a registry) or (ii) a trusted
    official link pointing to the specific artifact from a trustworthy
    retrieval record. NEITHER channel exists in this system: no
    verified-org registry is available to it, and every source URL it
    sees was supplied by the API caller alongside the text — there is
    no authenticated retrieval record, so a namespace match on a
    caller-supplied URL is a consistency check between two
    caller-supplied values, not independent authentication.

    Until a trusted mechanism exists this ALWAYS returns False, and
    says why. That is the honest state, not a stub to be worked
    around: a namespace match is recorded separately by
    _hosted_namespace_matched() and must never be re-described here
    as verified ownership. The "verified" ownership status stays
    reachable only through a future trusted channel; when one lands,
    it plugs in here and nowhere else.
    Returns (verified, reason).
    """
    org = (claimed_org or _extract_claimed_org(text)).lower()
    if not org:
        return False, "no claimed publisher named in the text"
    return False, (
        "no trusted verification mechanism is available: no verified-org "
        "registry, and the source URL is caller-supplied with no "
        "authenticated retrieval record, so a namespace match cannot "
        "independently establish organizational ownership"
    )


def _hosted_release_artifact(text: str, source_url: str = "") -> Tuple[bool, str]:
    """Verified hosted first-party evidence: the document behaves like a
    first-party release artifact (Q1, candidate) AND its ownership is
    independently established by trusted evidence (Q2b, verified).

    Returns (fires, reason). A candidate whose ownership is not
    established does NOT fire here — it is preserved as a candidate
    primary with uncertain ownership by the caller, never promoted.
    The reason names both stages, so a custody decision can explain
    itself instead of citing vague "cues".

    v1.8.3 (Arch notes 2026-11-06): Q2b is currently unreachable — no
    trusted verification mechanism exists — so this wrapper does not
    fire for any hosted artifact today. That is deliberate: a
    namespace match (Q2a) is recorded separately and is not ownership
    verification. When a trusted channel lands, it plugs into
    _hosted_ownership_verified() and this wrapper starts firing
    again without other changes.
    """
    candidate, org, cand_reason = _hosted_artifact_candidate(text, source_url)
    if not candidate:
        return False, f"not a hosted release artifact candidate: {cand_reason}"
    namespace_matched, ns_reason = _hosted_namespace_matched(text, source_url, org)
    verified, ver_reason = _hosted_ownership_verified(text, source_url, org)
    if not verified:
        return False, (
            f"hosted artifact candidate (claimed publisher {org!r}: "
            f"{cand_reason}); namespace "
            f"{'matched' if namespace_matched else 'did not match'} "
            f"({ns_reason}) but ownership not independently established: "
            f"{ver_reason}"
        )
    return True, (
        f"hosted release artifact: {cand_reason}; namespace matched "
        f"({ns_reason}); ownership independently established: {ver_reason}"
    )


def _gate_inferred_primary(
    declared_norm: str, inferred: str, text: str, source_url: str
) -> Tuple[str, bool]:
    """Gate an inferred PRIMARY behind positive first-party evidence.

    Returns (inferred, gated). When inferred is "primary" but nothing
    establishes that this publisher originated the claim, the inference
    drops to "secondary" and the caller must flag it with Arch's
    custody-uncertain wording. Non-primary inferences pass through.
    """
    if inferred == "primary" and not _has_first_party_primary_evidence(text, source_url):
        return "secondary", True
    return inferred, False


# Types that assert the document is NOT the originator of the claim:
# a declared secondary (or tertiary) source reports on somebody
# else's material, so the declaration itself settles custody as
# non-origin. (Arch ruling Dec 3, 2026 §1 — custody decision table.)
_CUSTODY_NON_ORIGIN_TYPES = {
    "secondary", "secondary_market_article", "news_article", "tertiary",
}


def _custody_uncertainty_warning_applies(
    declared_st: str, inferred_st: str, effective_st: str, gated: bool
) -> bool:
    """Decision table for the inferred-primary custody-uncertain flag.

    Arch ruling Dec 3, 2026 §1: the tidy patch's
    ``declared_st != "secondary"`` suppression is replaced, not
    patched — it suppresses on one label without establishing
    whether a real custody disagreement exists, and it cannot tell
    uncertainty about custody from disagreement about custody.

    Inputs are declared / inferred / effective custody. When the gate
    fired, ``inferred_st`` is already the post-gate "secondary" and
    the raw "primary" inference survives only as ``gated`` — so the
    table reads the raw inference through ``gated``. The flag asserts
    "available evidence does not establish that this publisher
    originated the claim"; it is warranted exactly when custody is
    genuinely uncertain or genuinely disputed:

    - gated False: no flag. Nothing ever claimed primary.
    - declared MISSING (auto / unknown / blank), a FORM type
      ("article", "generic_article", ...) or a non-custody role
      ("opinion", "social", ...): FIRE. The gate is the sole
      determinant of the effective type and the origin is
      undetermined. This is uncertainty, not disagreement — inferred
      and effective agree (both secondary) and the warning still
      fires, because agreement of the post-gate labels does not erase
      the unevidenced primary signal the gate recorded.
    - declared NON-ORIGIN and effective NON-ORIGIN: SUPPRESS. The
      declaration settles custody as non-origin and the effective
      type agrees; no live origin claim exists for the warning to
      qualify. (The AlphaSignal case: declared secondary, inferred
      secondary, effective secondary.)
    - declared NON-ORIGIN but effective elsewhere: FIRE. The
      declaration and the effective type disagree about custody.
    - declared HIGH-TRUST (primary / first_hand / official / expert /
      regulatory_filing): FIRE. The declaration claims origin, but
      the text's own primary inference could not be evidenced — a
      disagreement between the origin claim and the evidence.

    Only this warning's condition changes. The underlying gating
    reason, confidence, evidence and recommendation are untouched.
    """
    if not gated:
        return False
    declared = (declared_st or "").lower()
    effective = (effective_st or "").lower()
    if declared in _HIGH_TRUST_TYPES:
        return True
    if declared in _CUSTODY_NON_ORIGIN_TYPES:
        return effective not in _CUSTODY_NON_ORIGIN_TYPES
    return True


def resolve_source_type_v2(
    declared: str, text: str, source_url: str, genre: str
) -> Tuple[str, str, str, float, bool, Dict]:
    """Genre-aware source resolution.

    Returns (effective, declared_norm, inferred, confidence,
    genre_mismatch, notes). notes carries:
      first_party_exemption : bool — the exemption held the declared type
      exemption_reason      : str  — the deciding evidence, for flag text
      inferred_primary_gated: bool — an inferred PRIMARY was gated to
        SECONDARY for lack of first-party evidence (Arch 2026-11-04)
    genre_mismatch is True when the caller declared a high-trust type but the
    text/URL signals an article or secondary source.
    """
    effective, declared_norm, inferred, confidence = resolve_source_type(declared, text, source_url)
    genre_st = _GENRE_TO_SOURCE_TYPE.get(genre)
    genre_mismatch = False

    # Inferred-primary gate (Arch review 2026-11-04, Dealroom case): an
    # inferred PRIMARY with no positive first-party evidence is not
    # reported as primary at all. It drops to secondary — the safe
    # default for an article-form document — and the caller flags it
    # with Arch's custody-uncertain wording.
    # v1.8.4 (Arch review 2026-11-06): the downgrade used to apply
    # only when the caller declared a FORM type ("article"). An
    # auto-declared feed — how most daily-run feeds arrive — kept the
    # inferred primary as its EFFECTIVE type with the flag attached,
    # and the custody layer would still anchor it: a blog summary
    # quoting somebody else's DOI anchored (use_as_anchor) because the
    # gate fired on paper and changed nothing the verdict reads. The
    # gate now downgrades the effective type whenever it fires and the
    # type came from inference (auto/unknown/blank) or from a declared
    # form. A caller-DECLARED high-trust type is still reported as
    # declared — the declaration is the caller's claim, and the
    # custody-uncertain flag plus the language guardrail carry the
    # doubt — but no inferred primary survives the gate.
    inferred, gated = _gate_inferred_primary(declared_norm, inferred, text, source_url)
    if gated and (declared_norm in _FORM_TYPES or declared_norm in ("auto", "unknown", "")):
        effective = "secondary"
        confidence = max(confidence, 0.70)
    if gated and inferred == declared_norm:
        # Gaps build 2026-12-08 (run-39 gap 8): the gate resolved the
        # contradiction that produced the 0.40 conflict confidence
        # (a declared secondary vs an inferred primary that was
        # really a "methodology" mention in a news article) — the
        # gated inference now AGREES with the declaration, so the
        # confidence is the agreement value, not the conflict value.
        # Without this the custody layer reports a "mismatch" and
        # scales custody down for a contradiction that no longer
        # exists.
        confidence = max(confidence, 0.90)

    # First-party announcement exemption (Sieve gap 2026-11-02, generalized
    # 2026-11-04 per Arch): a declared high-trust type on a first-person
    # announcement keeps its type even when the genre signals an article.
    # The trigger is ownership + claim origin (the publisher's own voice
    # about its own action, no third-party attribution), NOT the URL
    # token — a blog URL neither grants nor denies the exemption. This
    # does NOT grant anchor status — custody, manipulation, and rumor
    # gates still apply downstream; it only stops the genre downgrade.
    # RC11 (D1, run-28): first-person RESEARCH conduct is the same
    # voice for a technical report ("We present GigaChat 4", "We
    # adapted the runners") — a report presenting its own model is
    # the publisher speaking about its own work, with the same
    # vetoes, so it earns the same exemption.
    fires, reason = _first_party_announcement(text)
    if not fires:
        _rf, _rr = _first_person_research(text)
        if _rf:
            fires, reason = True, _rr
    if (
        declared_norm in _HIGH_TRUST_TYPES
        and genre in _ARTICLE_GENRES
        and fires
    ):
        return declared_norm, declared_norm, inferred, max(confidence, 0.70), False, {
            "first_party_exemption": True,
            "exemption_reason": reason,
            "inferred_primary_gated": gated,
        }

    # Own-domain exemption (v1.8.8 r2, run-17 gap 2): a declared
    # high-trust type on a document whose feed-declared publisher
    # matches the source URL's own domain keeps its type even when
    # the genre signals an article and the text carries no
    # first-person announcement voice. Same vetoes as above; does NOT
    # grant anchor status — custody, manipulation, and rumor gates
    # still apply downstream; it only stops the genre downgrade.
    if (
        declared_norm in _HIGH_TRUST_TYPES
        and genre in _ARTICLE_GENRES
        and not fires
    ):
        own_fires, own_reason = _own_domain_exemption(text, source_url)
        if own_fires:
            return declared_norm, declared_norm, inferred, max(confidence, 0.70), False, {
                "first_party_exemption": True,
                "exemption_reason": own_reason,
                "inferred_primary_gated": gated,
            }

    # Declared high-trust but genre signals article/secondary → mismatch
    if declared_norm in _HIGH_TRUST_TYPES and genre in _ARTICLE_GENRES:
        confidence = min(confidence, 0.40)
        genre_mismatch = True
        if genre_st:
            effective = genre_st

    # Auto-inferred + genre gives a more specific type → use it
    elif declared_norm in ("auto", "unknown", "") and genre_st:
        effective = genre_st
        confidence = max(confidence, 0.70)

    return effective, declared_norm, inferred, confidence, genre_mismatch, {
        "first_party_exemption": False,
        "exemption_reason": reason,
        "inferred_primary_gated": gated,
    }


# ---------------------------------------------------------------------------
# Sub-scorers
# ---------------------------------------------------------------------------

def url_custody_bonus(text: str) -> Tuple[float, Dict[str, int]]:
    urls = re.findall(r"https?://\S+", text)
    counts = {"institutional": 0, "academic": 0, "social": 0, "web": 0}
    bonus = 0.0
    for u in urls:
        host = urlparse(u).netloc.lower()
        if any(host.endswith(d) for d in INSTITUTIONAL_DOMAINS):
            counts["institutional"] += 1
            bonus += 0.04
        # v1.8.8 r2: exact host / subdomain match, not substring —
        # "x.com" inside "wixx.com" counted a Reuters wire as social
        # (run-17 gap 9a, same class as the v1.8.4 academic-host fix).
        elif any(_host_is_or_subdomain(host, h) for h in ACADEMIC_HOSTS):
            counts["academic"] += 1
            bonus += 0.05
        elif any(_host_is_or_subdomain(host, h) for h in SOCIAL_HOSTS):
            counts["social"] += 1
            bonus -= 0.01
        else:
            counts["web"] += 1
            bonus += 0.015
    return max(-0.10, min(0.18, bonus)), counts


def source_custody_score(text: str, source_type: str, source_url: str = "") -> Tuple[float, str, List[str]]:
    st = infer_source_type(text, source_type, source_url)
    base = SOURCE_TYPE_WEIGHTS.get(st, SOURCE_TYPE_WEIGHTS["unknown"])
    evidence_hits = count_matches(EVIDENCE_MARKERS, text)
    anon_hits = len(re.findall(r"\b(anonymous|unnamed|source familiar|people are saying|rumor)\b", text, re.I))
    quote_hits = count_matches(QUOTE_PAT, text)
    url_bonus, url_counts = url_custody_bonus(text)
    score = base + min(evidence_hits * 0.035, 0.18) + url_bonus + min(quote_hits * 0.02, 0.08) - min(anon_hits * 0.07, 0.25)
    clues: List[str] = []
    if evidence_hits:
        clues.append(f"evidence markers: {evidence_hits}")
    if anon_hits:
        clues.append(f"anonymous/rumor markers: {anon_hits}")
    if quote_hits:
        clues.append(f"long quoted passages: {quote_hits}")
    for k, label in [
        ("institutional", "institutional links (.gov/.edu/.mil)"),
        ("academic", "academic links (DOI/arXiv/PubMed)"),
        ("social", "social-platform links"),
        ("web", "other web links"),
    ]:
        if url_counts[k]:
            clues.append(f"{label}: {url_counts[k]}")
    return clamp(score), SOURCE_LABELS.get(st, SOURCE_LABELS["unknown"]), clues


def evidence_breakdown(text: str, sent_count: int) -> Tuple[float, int, int, List[str]]:
    """Count anchored vs unanchored evidence markers.

    'Anchored' means the marker has a nearby number, URL, date, or proper-noun
    pair inside the text. This does NOT mean externally verified — a manipulator
    can salt anchors near evidence words. Use alongside pressure and certainty_bias.
    """
    anchored = 0
    unanchored = 0
    snippets: List[str] = []
    for m in EVIDENCE_MARKERS.finditer(text):
        ws = max(0, m.start() - 80)
        we = min(len(text), m.end() + 80)
        window = text[ws:we]
        if SPEC_WINDOW.search(window):
            anchored += 1
        else:
            unanchored += 1
        if len(snippets) < 5:
            snippets.append(re.sub(r"\s+", " ", window).strip())
    weighted = anchored + unanchored * 0.3
    return clamp(weighted / max(sent_count, 1)), anchored, unanchored, snippets


def shouting_score(text: str) -> float:
    """Detect excessive all-caps without penalising legitimate acronyms (NASA, SEC, etc.)."""
    long_words = re.findall(r"\b[A-Za-z]{4,}\b", text)
    if len(long_words) < 8:
        return 0.0
    all_caps = sum(1 for w in long_words if w.isupper())
    if all_caps < 4:
        return 0.0
    ratio = all_caps / len(long_words)
    return 0.0 if ratio < 0.20 else clamp((ratio - 0.20) * 5.0)


def attribution_score(text: str) -> float:
    """Ratio of quoted passages with a nearby name + attribution verb."""
    attributed = 0
    bare = 0
    for m in QUOTE_PAT.finditer(text):
        window = text[max(0, m.start() - 120):min(len(text), m.end() + 120)]
        if ATTRIBUTION_VERB.search(window) and NAME_PAT.search(window):
            attributed += 1
        else:
            bare += 1
    return 0.0 if attributed + bare == 0 else clamp(attributed / (attributed + bare))


# A dated feed header satisfies the timestamp requirement for an
# X news post (RC11, D3, run-29): the header date ("November 27,
# 2026") is a receipt date, and the receipt ladder already treats
# it as one. Only the header zone (first 600 chars) counts — a date
# buried in the body is not the post's timestamp. (signal_extract.py
# carries the same pattern for the brief's receipt ladder.)
_HEADER_MONTH_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)"
    r"\s+\d{1,2},\s*\d{4}\b",
    re.I,
)


def assess_x_news_post(text: str, source_url: str = "") -> Dict:
    """Return a receipt-focused assessment for X/Twitter breaking-news posts."""
    urls = re.findall(r"https?://\S+", text)
    hosts = [urlparse(u).netloc.lower() for u in urls]
    non_social_links = [
        u for u, host in zip(urls, hosts)
        if not any(h in host for h in SOCIAL_HOSTS) and "t.co" not in host
    ]
    primary_links = [
        u for u, host in zip(urls, hosts)
        if any(host.endswith(d) for d in INSTITUTIONAL_DOMAINS)
        or any(h in host for h in ACADEMIC_HOSTS)
        or any(h in host for h in ("reuters.com", "apnews.com", "sec.gov", "courtlistener.com"))
    ]
    receipt_hits = count_matches(X_NEWS_RECEIPTS, text) + len(primary_links)
    weak_hits = count_matches(X_NEWS_WEAK_CHAIN, text)
    bait_hits = count_matches(X_ENGAGEMENT_BAIT, text)
    has_timestamp = bool(X_TIMESTAMP.search(text)) or bool(
        _HEADER_MONTH_DATE_RE.search(text[:600]))
    has_non_social_link = bool(non_social_links or primary_links)
    receipt_score = clamp(
        receipt_hits * 0.22
        + (0.20 if has_timestamp else 0.0)
        + (0.22 if has_non_social_link else 0.0)
        - weak_hits * 0.16
        - bait_hits * 0.18
    )
    return {
        "kind": "x_news_post",
        "receipt_score": round(receipt_score, 3),
        "receipt_markers": receipt_hits,
        "weak_chain_markers": weak_hits,
        "engagement_bait_markers": bait_hits,
        "has_timestamp": has_timestamp,
        "has_non_social_link": has_non_social_link,
        "primary_links": primary_links[:3],
        "non_social_links": non_social_links[:3],
    }

# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

ACTION_IMPERATIVES = {
    "use_as_anchor": "Anchor-grade primary source — suitable to anchor the evidence chain for the claim it directly supports. Custody is proximity, not proof of truth.",
    "verify_primary": "Usable signal; verify key claims at the primary source.",
    "treat_as_lead": "Treat as lead only; do not pass forward as evidence.",
    "seek_receipts": "Request receipts before trusting.",
    "drop": "Do not pass forward without independent verification.",
    "reject": "Reject as evidence.",
}


def custody_warning_level(custody: float, st_confidence: float, declared_st: str = "") -> str:
    # "mismatch" means the CALLER declared a source type the text contradicts.
    # An undeclared/auto analysis with weak inference is "uncertain", not a
    # mismatch: the caller declared nothing, so nothing can be mismatched.
    # (Previously every auto-mode text with unknown inference reported
    # "Source-type declaration mismatch" in the triage summary.)
    caller_declared = (declared_st or "").lower() not in ("", "auto", "unknown")
    if st_confidence < 0.50:
        return "mismatch" if caller_declared else "uncertain"
    if custody < 0.45:
        return "weak"
    if custody < 0.70:
        return "watch"
    return "clean"


def build_triage_summary(
    *,
    custody_warning: str,
    certainty_bias: float,
    pressure: float,
    attack_hits: int,
    anchored_n: int,
    unanchored_n: int,
    action: str,
) -> str:
    parts = [{"weak": "Weak custody", "mismatch": "Source-type declaration mismatch", "uncertain": "Source type uncertain", "watch": "Mid custody", "clean": "Solid custody"}.get(custody_warning, "Unknown custody state")]
    if attack_hits >= 1:
        parts.append("attack language present")
    if pressure >= 0.55:
        parts.append("high pressure language")
    if certainty_bias >= 0.55:
        parts.append("high certainty bias")
    if unanchored_n > anchored_n and unanchored_n >= 2:
        parts.append("unanchored evidence terms")
    return f"{' + '.join(parts)}. {ACTION_IMPERATIVES.get(action, '')}".strip()

# ---------------------------------------------------------------------------
# CFT-inspired internal coherence scorer
# ---------------------------------------------------------------------------

# A line that is a list/table row, not prose (v1.8.7, B2): a bullet or
# numbered-list line, or any line carrying a pipe (markdown table row).
_LIST_TABLE_LINE_RE = re.compile(
    r"^\s*(?:[-*\u2022\u2013—]\s|\d{1,3}[.)]\s|[A-Za-z][.)]\s)|\|",
)


def _is_table_list_line(ln: str) -> bool:
    """True when a line is a list/table row, not prose. Besides the
    bullet/numbered/pipe shapes, a benchmark-grid row counts: a
    label plus a run of bare numbers ("LiveCodeBench v6: 88.82,
    85.40, ...", "SWE-bench Verified (7-hour timeout): 80.89, ...").
    RC11 (D2, run-28): the table-heavy primary's grid rows carry no
    pipes or bullets, so they used to count as prose and drag the
    connective/diversity signals down for reasons that say nothing
    about the argument. A prose sentence with a few numbers and no
    colon ("the scores were 80, 90, and 70 in three runs") stays
    prose; a colon-bearing line needs three numbers and either a
    40% numeric share or a short line (<= 20 words, run-29: price
    rows like "d1.3-ultra (Liquid AI): Decision Index v2.1 76.4,
    $133 cost per 1M tasks, 191 ms time per task" are discursive
    but still table rows). $-amounts and parenthesized rounded
    values count as numbers.
    """
    if _LIST_TABLE_LINE_RE.search(ln) is not None:
        return True
    s = ln.strip()
    if ":" not in s:
        return False
    label, _, rest = s.partition(":")
    if not (2 <= len(label.strip()) <= 80) or not rest.strip():
        return False
    toks = re.findall(r"[^\s,;]+", rest)
    if len(toks) < 3:
        return False
    # RC11 (D2, run-29): price/score rows carry $-amounts and
    # parenthesized rounded values ("75.9 (76 rounded), $345, 154
    # ms") — those are numeric tokens too. A short line (<= 20
    # words) with three numbers is a table row even when its
    # rest is discursive ("d1.3-ultra (Liquid AI): Decision Index
    # v2.1 76.4, $133 cost per 1M tasks, 191 ms time per task").
    # A sentence-final value carries its period ("66.3 vs 60.1.")
    # — strip it, or the last number in every grid row is invisible.
    nums = [t for t in toks
            if re.fullmatch(r"\$?\d+(?:\.\d+)?(?:%|[BMKT])?",
                            t.strip("()."))]
    return len(nums) >= 3 and (
        len(nums) >= len(toks) * 0.4 or len(s.split()) <= 20)


def _table_list_split(text: str) -> Tuple[float, str]:
    """Return (table/list line share, prose-only text).

    Share is list/table lines over non-empty lines. A list/table is not
    by itself contradictory, so callers score coherence on the prose
    lines only when the share is high, and suppress the low-coherence
    flag when it dominates the document.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0, ""
    is_lt = [_is_table_list_line(ln) for ln in lines]
    share = sum(is_lt) / len(lines)
    prose = "\n".join(ln for ln, flag in zip(lines, is_lt) if not flag)
    return share, prose


def _coherence_components(words: list, sentences: list) -> tuple:
    """The three coherence components, each 0..1: (connective density,
    lexical diversity, sentence-length variance). Kept separate from
    _score_internal_coherence so the flag site can tell WHY a score
    is low — a doc that is varied and non-uniform but uses no essay
    connectives is not "repetitive or logically unconnected"."""
    if len(words) < 10:
        return (0.50, 0.50, 0.50)
    text_lower = " ".join(words).lower()
    connective_hits = len(CONNECTIVES.findall(text_lower))
    connective_score = min(connective_hits / max(len(sentences), 1) / 0.25, 1.0)
    lex_div = len(set(w.lower() for w in words)) / len(words)
    diversity_score = min(max((lex_div - 0.25) / 0.40, 0.0), 1.0)
    if len(sentences) >= 3:
        lens = [len(s.split()) for s in sentences if s.strip()]
        if len(lens) >= 3:
            mean_l = sum(lens) / len(lens)
            cv = (sum((l - mean_l) ** 2 for l in lens) / len(lens)) ** 0.5 / max(mean_l, 1)
            variance_score = min(cv / 0.5, 1.0)
        else:
            variance_score = 0.5
    else:
        variance_score = 0.5
    return (connective_score, diversity_score, variance_score)


def _score_internal_coherence(words: list, sentences: list) -> float:
    """Estimate internal logical coherence of the text (CFT-inspired).

    Measures three signals:
      1. Logical connective density — structured argument flow (therefore,
         because, however, although, etc.)
      2. Lexical diversity — repetitive text scores low; varied vocab scores high.
      3. Sentence-length variance — natural prose varies; mechanical repetition
         or copy-paste padding shows as very uniform sentence lengths.

    High score (>0.65): well-structured, non-repetitive argument.
    Mid score (0.35–0.65): typical web writing, mixed quality.
    Low score (<0.35): repetitive, circular, or logically unconnected.

    This does NOT assess truth — a coherent argument can still be wrong.
    """
    if len(words) < 10:
        return 0.50

    conn, div, var = _coherence_components(words, sentences)
    return round(clamp(0.45 * conn + 0.40 * div + 0.15 * var), 3)


# ---------------------------------------------------------------------------
# Footer sponsorship / financial-involvement disclosure (v1.8.9, run-20
# gap 11b): most news runs a "Sponsored by X" / "Paid for by Y" /
# "funded by Z" line at the foot of the article. That line is a
# directional-bias signal, not informational certainty — the piece's
# claims are positioned, not neutral. The disclosure is RECORDED
# (kind/org/snippet) and flagged; kinds sponsored / paid_partnership /
# funded also earn the +0.12 bias_risk bump (follow-on 2026-11-19 —
# Taylor's yes). The two new kinds are footer-gated by design (see
# analyze()): "paid partnership" and "funded by" are ordinary
# reporting phrases in the body, so only a footer disclosure — the
# piece disclosing its own financial involvement — earns the bump.
# "partnership" (unpaid) and "affiliate" kinds do not bump.
# Footer zone: the last 15% of characters, at least the final 200
# characters so a short article still has a real footer window; a
# text under 400 characters counts whole (short-form posts put the
# disclosure anywhere). First matching pattern wins. Org capture is
# best-effort (capitalized run after by/with); the snippet always
# carries the full matched text.
# ---------------------------------------------------------------------------

# Org capture: a capitalized run of 1-4 words. A dot counts only when
# followed by a word character ("U.S. Steel"), never as a sentence
# end ("Acme Corp. All rights reserved" stops at "Corp").
_ORG_WORD = r"(?:(?:[A-Z]\.){2,}|[A-Z][\w&'-]*)"
_ORG = "(" + _ORG_WORD + r"(?:[ \t]+(?:and[ \t]+|&[ \t]+)?" + _ORG_WORD + "){0,3})"

_SPONSORSHIP_PATTERNS = [
    ("sponsored", re.compile(
        r"(?i:\bsponsored\s+(?:content\s+)?by\s+(?:the\s+)?)" + _ORG)),
    ("sponsored", re.compile(
        r"(?i:\bthis\s+(?:article|post|story|piece|video)\s+is\s+sponsored\b)")),
    ("sponsored", re.compile(r"(?i:\bsponsored\s+(?:content|post|article)\b)")),
    ("paid_partnership", re.compile(
        r"(?i:\bpaid\s+partnership\s+(?:with\s+(?:the\s+)?)?)" + _ORG)),
    ("paid_partnership", re.compile(r"(?i:\bpaid\s+partnership\b)")),
    ("paid_partnership", re.compile(
        r"(?i:\bpaid\s+for\s+by\s+(?:the\s+)?)" + _ORG)),
    ("partnership", re.compile(
        r"(?i:\bin\s+partnership\s+with\s+(?:the\s+)?)" + _ORG)),
    ("funded", re.compile(
        r"(?i:\b(?:funded|funding\s+provided)\s+(?:in\s+part\s+)?by\s+(?:the\s+)?)"
        + _ORG)),
    ("affiliate", re.compile(r"(?i:\baffiliate\s+links?\b)")),
    ("affiliate", re.compile(r"(?i:\bwe\s+may\s+earn\s+(?:a\s+)?commission\b)")),
    ("affiliate", re.compile(r"(?i:\bas\s+an\s+affiliate\b)")),
    ("affiliate", re.compile(r"(?i:\baffiliate\s+disclosure\b)")),
]


def _footer_sponsorship_disclosure(raw: str) -> Dict:
    """Scan the footer zone for a sponsorship / funding disclosure.

    Returns {"present", "kind", "org", "snippet", "zone"} — kind is one
    of sponsored / paid_partnership / partnership / funded / affiliate.
    A "sponsored" mention in the body is NOT a footer disclosure; only
    the footer zone counts.
    """
    text = raw or ""
    if not text.strip():
        return {"present": False, "kind": "", "org": "",
                "snippet": "", "zone": "footer"}
    if len(text) <= 400:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        explicit = re.match(r"^(?:disclosure|funding|sponsorship)\s*:", lines[-1], re.I)
        if len(lines) < 2 and not explicit:
            return {"present": False, "kind": "", "org": "", "snippet": "", "zone": "unknown"}
        footer = re.sub(r"^(?:disclosure|funding|sponsorship)\s*:\s*", "", lines[-1], flags=re.I)
    else:
        footer_len = max(int(len(text) * 0.15), 200)
        footer = text[-footer_len:]
    for kind, pattern in _SPONSORSHIP_PATTERNS:
        m = pattern.search(footer)
        if not m or (len(text) <= 400 and m.start() != 0):
            continue
        if len(text) <= 400:
            tail = footer[m.end():].strip()
            if not re.fullmatch(r"[.!]?(?:\s*All rights reserved[.]?)?", tail, re.I):
                continue
        org = ""
        if m.lastindex and m.group(1):
            org = m.group(1).strip().rstrip(".,;:")
        snippet = m.group(0).strip()
        if len(snippet) > 120:
            snippet = snippet[:117].rstrip() + "..."
        return {"present": True, "kind": kind, "org": org,
                "snippet": snippet, "zone": "footer"}
    return {"present": False, "kind": "", "org": "",
            "snippet": "", "zone": "footer"}


# ---------------------------------------------------------------------------
# Main analyze()
# ---------------------------------------------------------------------------

def analyze(
    text: str,
    *,
    source_type: str = "auto",
    source_name: str = "unknown",
    source_url: str = "",
    language: Optional[str] = "en",
) -> Dict:
    """Analyze text and return a JSON-serializable assessment dict.

    Parameters
    ----------
    text        : The text to analyze.
    source_type : Custody hint — auto|first_hand|primary|official|expert|
                  secondary|tertiary|anonymous|social|opinion|unknown.
                  'auto' runs shallow inference from the text and URL.
    source_name : Publication, person, or system that produced the text.
    source_url  : URL of the source if available (improves custody inference).
    language    : Declared language code. English is the backward-compatible
                  default; use Spanish ("es") for the starter Spanish pack,
                  or another code for honest structural-only fallback.
    """
    raw = text or ""
    normalized = re.sub(r"\s+", " ", raw).strip()
    words = re.findall(r"\b\w+\b", normalized)
    word_count = len(words)
    sentences = sentence_split(raw)
    sent_count = max(len(sentences), 1)
    language_assessment: Dict = {}
    language_routing: Dict = {}
    if _I18N_AVAILABLE:
        # v1.8.9 (run-20 gap 1): the language layer is custody-blind —
        # its has_strong_custody counts only inline DOIs/URLs in the
        # text, so a clean first-party announcement with no inline URL
        # always scores False and its verdict falls through to
        # treat_as_lead, downgrading a custody-verified anchor for no
        # lexical reason (four runs in a row). Pass the same
        # first-party evidence the source-type resolution uses below
        # (announcement voice, or own-domain corroboration, with the
        # same third-party / secondary-reporting vetoes) as a custody
        # hint. It tells the language layer what the main analyzer
        # already knows; it never overrides a lexical risk finding,
        # and a laundered or impersonating primary never earns it
        # (the vetoes and the domain match fail for those).
        _fp_fires, _fp_reason = _first_party_announcement(raw)
        _own_fires, _own_reason = _own_domain_exemption(raw, source_url)
        language_assessment = analyze_language_layer(
            raw, language=language,
            strong_custody=bool(_fp_fires or _own_fires),
        )
        language_routing = language_assessment.get("language", {})

    if language_routing.get("mode") == "structural_only":
        language_note = language_routing.get(
            "note",
            "Lexical risk is unavailable for this language; structural-only guardrails apply.",
        )
    elif language_routing.get("calibration") == "starter_partial":
        language_note = (
            "Spanish starter lexicon active. Results include language-aware risk checks, "
            "but the pack is not yet corpus-calibrated to English parity."
        )
    elif language_routing.get("warning"):
        language_note = language_routing["warning"]
    else:
        language_note = (
            "Text appears non-English but no language-aware layer was available; "
            "scores will be conservative."
            if looks_non_english(raw) else ""
        )

    # Raw hit counts
    cert_hits = count_matches(CERTAINTY, raw)
    hedge_hits = count_matches(HEDGES, raw)
    hype_hits = count_matches(HYPE, raw)
    urgent_hits = count_matches(URGENCY, raw)
    spec_hits = count_matches(SPECIFICITY, raw)
    logic_hits = count_matches(LOGIC, raw)
    bias_hits = count_matches(BIAS_INCENTIVE, raw)
    attack_hits = count_matches(ATTACK_LANGUAGE, raw)
    filler_hits = count_matches(FILLER, raw)
    exclaims = raw.count("!")

    # Genre detection (Phase 1.2 — requires signal_extract.py)
    source_genre = "generic_article"
    if _EXTRACT_AVAILABLE:
        source_genre = detect_genre(normalized, source_url)
    # v1.8.9 (run-20 gap 5): a first-party announcement is a release,
    # not a market snapshot — the detector keys on $ amounts and
    # benchmark-index names and cannot see voice, so the run-20
    # primary landed as financial_market_snapshot and the Nov 18 one
    # as news_article. The announcement check carries the
    # third-party / secondary-reporting vetoes, so a news article
    # quoting announcement voice keeps its genre. official_release
    # maps to "official" (high-trust) and is outside _ARTICLE_GENRES,
    # so the override also stops the genre-mismatch downgrade for a
    # declared primary — the same outcome the first-party exemption
    # already produces downstream, stated at the genre instead.
    # v1.8.9 (run-23 gap 2): the same override for a formal
    # third-person release. The announcement check needs first-person
    # voice, which a corporate press release does not use ("Today
    # Anthropic, PBC priced ..."), so the run-23 primary landed as
    # news_article. The own-domain exemption already establishes the
    # same facts the announcement check would — the feed-declared
    # publisher matches the source URL's own domain, with the same
    # third-party / secondary-reporting vetoes — so it earns the
    # same genre. A news article quoting the release keeps its
    # genre: its publisher does not match the release's subject org
    # on its own domain. Note this also re-labels a third-person
    # vendor summary hosted on the vendor's own domain (the run-17
    # Qwen case) as official_release — a slight overstatement kept
    # because the type was already held at primary for that doc by
    # the same exemption.
    summary_copy = bool(re.search(
        r"(?im)^\s*(?:note:\s*)?(?:the (?:full|original) [^\n]{0,90}?\b(?:summari[sz]ed|paraphrased) here\b|"
        r"(?:this is |what follows is )?(?:an? |our )?(?:summary|paraphrase) of (?:the |an? )?(?:original |vendor.?s )?(?:post|release|announcement)\b)",
        raw[:1800]))
    if source_genre in _GENRE_OVERRIDE_ANNOUNCEMENT:
        _ann_fires, _ann_reason = _first_party_announcement(raw)
        # Own-domain route (run-23 gap 2, narrowed 2026-11-22): only
        # for a caller-DECLARED high-trust type, mirroring the
        # exemption's own scope in resolve_source_type_v2. Without
        # the declared-type gate, any secondary news article on its
        # own domain (the run-23 Dealroom feed: declared secondary,
        # dealroom.co) would be re-labelled official_release — a
        # mislabel. The target case declares primary.
        _declared_high_trust = (source_type or "unknown").lower() in _HIGH_TRUST_TYPES
        _own_fires, _own_reason = _own_domain_exemption(raw, source_url)
        if not summary_copy and (_ann_fires or (_declared_high_trust and _own_fires)):
            source_genre = "official_release"
    x_post_assessment: Dict = {}
    if source_genre == "x_news_post":
        x_post_assessment = assess_x_news_post(raw, source_url)

    # Custody — genre-aware resolution prevents article pages from being classed as primary
    if _EXTRACT_AVAILABLE:
        effective_st, declared_st, inferred_st, st_confidence, genre_mismatch, resolve_notes = \
            resolve_source_type_v2(source_type, raw, source_url, source_genre)
    else:
        effective_st, declared_st, inferred_st, st_confidence = \
            resolve_source_type(source_type, raw, source_url)
        genre_mismatch = False
        inferred_st, gated_fallback = _gate_inferred_primary(declared_st, inferred_st, raw, source_url)
        # v1.8.4: same gate-downgrade scope as resolve_source_type_v2 —
        # an inferred primary with no first-party evidence drops the
        # effective type whenever the type came from inference, not
        # only for declared form types.
        if gated_fallback and (declared_st in _FORM_TYPES or declared_st in ("auto", "unknown", "")):
            effective_st = "secondary"
            st_confidence = max(st_confidence, 0.70)
        if gated_fallback and inferred_st == declared_st:
            # Gaps build 2026-12-08 (run-39 gap 8): same restoration
            # as resolve_source_type_v2 — the gate resolved the
            # contradiction behind the 0.40 conflict confidence, so
            # the gated inference agreeing with the declaration
            # carries the agreement value.
            st_confidence = max(st_confidence, 0.90)
        resolve_notes = {
            "first_party_exemption": False,
            "exemption_reason": _first_party_announcement(raw)[1],
            "inferred_primary_gated": gated_fallback,
        }

    from statistical_evidence import LABELS, passage_evidence, statistics
    economic_claims = statistics(raw)
    receipt = passage_evidence(raw, source_url, declared_st, economic_claims, source_name,
                               unresolved_genre=genre_mismatch and word_count <= 100)
    if receipt:
        effective_st = receipt["document_type"]
        inferred_st = effective_st
        genre_mismatch = False
        resolve_notes["inferred_primary_gated"] = False
        if receipt["status"] == "matched_release_excerpt":
            source_genre = "official_release"
            st_confidence = 0.95
        elif effective_st == "unknown":
            st_confidence = 0.40

    # Hosted-artifact ownership separation (Arch objection 2026-11-05,
    # v1.8.2; Arch notes 2026-11-06, v1.8.3): Q1 (behaves like a
    # first-party release artifact), Q2a (the hosting location matches
    # the claimed identity — recorded independently), and Q2b
    # (ownership independently established by TRUSTED evidence) are
    # separate questions. A namespace match is not ownership
    # verification: the source URL is caller-supplied, so the match
    # is a consistency check between two caller-supplied values, not
    # independent authentication. A candidate whose ownership is NOT
    # established is preserved as a candidate primary with uncertain
    # ownership: its source-type confidence is capped below the
    # verified-primary bar (0.70) so it can never anchor and gets the
    # custody question, and it is flagged by name below. It is NOT
    # silently demoted to secondary — the candidacy itself is evidence
    # worth keeping visible.
    # v1.8.4 (Arch review 2026-11-06): the cap used to lift when
    # independent first-party evidence existed — but the only evidence
    # that could ever lift it for a hosted document was
    # document-internal suggestion (announcement voice, a quoted DOI),
    # which is exactly the self-certification the hosted repair was
    # built to distrust: the Acme fake plus one "Today we are
    # releasing..." sentence escaped the cap and anchored. A verified
    # academic/institutional host cannot coincide with an artifact-host
    # URL, so no legitimate escape exists. The cap now lifts ONLY on
    # verified ownership (Q2b) — currently unreachable, by design.
    hosted_candidate, hosted_claimed_org, hosted_candidate_reason = \
        _hosted_artifact_candidate(raw, source_url)
    hosted_namespace_matched, hosted_namespace_reason = \
        _hosted_namespace_matched(raw, source_url, hosted_claimed_org)
    hosted_verified, hosted_verified_reason = \
        _hosted_ownership_verified(raw, source_url, hosted_claimed_org)
    hosted_ownership_uncertain = bool(
        hosted_candidate
        and not hosted_verified
    )
    if hosted_ownership_uncertain:
        st_confidence = min(st_confidence, 0.60)

    custody_raw, custody_label, custody_clues = source_custody_score(raw, effective_st, source_url)
    # st_confidence scales custody: prevents laundering weak text through a declared 'primary' label
    custody = custody_raw * (0.65 + 0.35 * st_confidence)

    # Sub-scores
    specificity = clamp((spec_hits / sent_count) * 0.9)
    evidence, anchored_n, unanchored_n, evidence_snips = evidence_breakdown(raw, sent_count)
    attribution = attribution_score(raw)
    logic_density = clamp((logic_hits / sent_count) * 0.8)
    shouting = shouting_score(raw)

    # Density-normalized pressure components
    cert_density = cert_hits / sent_count
    hedge_density = hedge_hits / sent_count
    hype_density = hype_hits / sent_count
    urgent_density = urgent_hits / sent_count
    exclaim_density = exclaims / sent_count
    attack_density = attack_hits / sent_count
    filler_density = filler_hits / sent_count
    # Filler is less punitive for natural speech contexts
    filler_load = filler_density * (0.15 if effective_st in ("first_hand", "social") else 0.25)

    signal = clamp(0.25 + specificity * 0.25 + evidence * 0.25 + logic_density * 0.15 + custody * 0.20 + attribution * 0.05)
    pressure = clamp(hype_density * 1.2 + urgent_density * 1.5 + cert_density * 0.5 + exclaim_density * 0.4 + shouting * 0.6 + attack_density * 0.9)
    custody_gap = max(0.0, 0.55 - custody)
    evidence_gap = max(0.0, 0.40 - evidence)
    certainty_bias = clamp(cert_density * 1.3 - hedge_density * 0.5 + custody_gap * 0.4 + evidence_gap * 0.3)
    # v1.8.9 (run-20 gap 11b + follow-on): footer sponsorship /
    # funding disclosure. The +0.12 bias bump fires for the word
    # "sponsored" anywhere in the text (pinned) AND for a footer
    # disclosure of kind sponsored / paid_partnership / funded. The
    # two new kinds are footer-gated by design: "paid partnership"
    # and "funded by" are ordinary reporting phrases in the body
    # ("funded by the National Science Foundation"), so only a footer
    # disclosure — the piece disclosing its own financial involvement
    # — earns the bump. "partnership" (unpaid) and "affiliate" kinds
    # do not bump.
    sponsorship = _footer_sponsorship_disclosure(raw)
    _disclosure_bump = sponsorship["kind"] in (
        "sponsored", "paid_partnership", "funded")
    bias_risk = clamp(bias_hits * 0.07 + attack_hits * 0.05
                      + (0.12 if ("sponsored" in raw.lower()
                                  or _disclosure_bump) else 0.0))
    manipulation_risk = clamp(pressure * 0.48 + certainty_bias * 0.32 + bias_risk * 0.20)
    noise = clamp(0.18 + filler_load + pressure * 0.32 + (1.0 - signal) * 0.30)
    overall = clamp(signal * 0.40 + custody * 0.35 + evidence * 0.15 + attribution * 0.05 - manipulation_risk * 0.30 - certainty_bias * 0.15)

    # Hard caps: high pressure or attack language puts a ceiling on overall confidence
    if pressure >= 0.65:
        overall = min(overall, 0.40)
    if attack_hits >= 1:
        overall = min(overall, 0.40)
    if attack_hits >= 2:
        overall = min(overall, 0.25)
    # Short-text cap: a dense but tiny passage can't earn high confidence on its own
    if word_count < 50:
        overall = min(overall, 0.55)
    if x_post_assessment:
        receipt_score = x_post_assessment.get("receipt_score", 0.0)
        weak_chain_hits = x_post_assessment.get("weak_chain_markers", 0)
        bait_hits = x_post_assessment.get("engagement_bait_markers", 0)
        # X news can be useful as a lead, but social custody is not receipt-grade
        # without off-platform or primary confirmation.
        overall = min(overall, 0.62 if receipt_score >= 0.55 else 0.42)
        if weak_chain_hits or bait_hits:
            manipulation_risk = clamp(manipulation_risk + weak_chain_hits * 0.04 + bait_hits * 0.06)
            certainty_bias = clamp(certainty_bias + weak_chain_hits * 0.04)

    # v1.8.7, B2: when table/list lines exceed 25% of the doc's lines,
    # coherence is scored on prose lines only — table rows drag the
    # connective/diversity signals down for reasons that say nothing
    # about the argument, and a list/table is not by itself
    # contradictory.
    table_list_share, _prose_only = _table_list_split(raw)
    if table_list_share > 0.25:
        _coh_words = re.findall(r"\b\w+\b", _prose_only)
        _coh_sentences = sentence_split(_prose_only)
        internal_coherence = _score_internal_coherence(_coh_words, _coh_sentences)
    else:
        _coh_words, _coh_sentences = words, sentences
        internal_coherence = _score_internal_coherence(words, sentences)
    certainty_to_evidence_gap = certainty_bias - evidence
    band_width = 0.10 + (manipulation_risk + certainty_bias) * 0.12
    confidence_low = clamp(overall - band_width)
    confidence_high = clamp(overall + band_width * 0.4)

    # Flags
    flags: List[str] = []
    if custody < 0.45:
        flags.append("Weak source custody: treat as lead, not conclusion.")
    if certainty_bias > 0.55:
        flags.append("Certainty bias: claims sound more final than support appears to justify.")
    if pressure > 0.55:
        flags.append("High pressure language: possible manipulation, hype, panic, or sales framing.")
    if evidence < 0.20 and cert_hits >= 2:
        flags.append("Strong claims with low evidence markers: demand receipts.")
    if unanchored_n > anchored_n and (anchored_n + unanchored_n) >= 2:
        flags.append("Evidence terms appear without nearby numbers, links, or names: unanchored, not anchored.")
    if bias_risk > 0.35:
        flags.append("Possible incentive/bias language: inspect who benefits.")
    if sponsorship["present"]:
        # v1.8.9 (run-20 gap 11b): a footer disclosure is a
        # directional-bias signal vs informational certainty — the
        # piece's claims are positioned, not neutral information.
        _sp_org = f" — {sponsorship['org']}" if sponsorship["org"] else ""
        flags.append(
            f"Sponsorship disclosure in footer ({sponsorship['kind']}{_sp_org}): "
            "a paid/financial involvement is disclosed — directional-bias "
            "signal; weigh the claims as positioned, not as neutral information."
        )
    if attack_hits:
        flags.append("Attack/dehumanizing language detected: may be identity bait, not analysis.")
    if word_count < 50:
        flags.append("Short text: limited context; confidence capped.")
    if internal_coherence < 0.30 and word_count >= 50:
        if source_genre in ("financial_market_snapshot", "global_macro_market_update"):
            flags.append(
                "Table-heavy market snapshot: argument coherence scoring is not the primary "
                "signal mode for this genre — use evidence shape and signal brief instead."
            )
        elif table_list_share <= 0.40:
            # v1.8.9 (run-20 gap 13): the flag's wording is "repetitive
            # or logically unconnected" — but the score's connective
            # component (45% weight) expects essay prose, and
            # benchmark reporting uses almost no logical connectives
            # (AlphaSignal: 0 in 63 sentences, score 0.28) while
            # staying varied and non-uniform. When diversity and
            # sentence variance are both healthy, the low score is
            # connective-driven, not repetition-driven, and the flag
            # is a false positive — suppress it. A genuinely
            # repetitive or uniform doc still flags.
            # RC11 (D2, run-29): the same connective gap hits a
            # table-structured doc (share > 0.25, so coherence
            # already scores prose-only) whose sentences are varied
            # (var healthy) but whose vocabulary repeats the same
            # model names and index terms by design — a structured
            # analysis with headings, bullets and a score table is
            # organized, not repetitive. Suppress when the doc is
            # table-structured AND sentence variance is healthy;
            # a uniform or genuinely repetitive doc still flags.
            _conn, _div, _var = _coherence_components(_coh_words, _coh_sentences)
            if _div < 0.35 or _var < 0.35:
                if not (table_list_share > 0.25 and _var >= 0.35):
                    flags.append("Low internal coherence: argument appears repetitive or logically unconnected.")
    # Phase 1.6: house-view and forward-looking flags for investment strategy commentary
    if source_genre == "investment_strategy_commentary":
        flags.append(
            "House view / institutional positioning: allocation claims reflect "
            "an asset manager's strategic thesis — not independent primary financial data."
        )
        flags.append(
            "Forward-looking allocation claims: overweight/underweight/tactical views "
            "are expressions of conviction, not receipt-grade assertions."
        )
    if x_post_assessment:
        flags.append(
            "X news post: treat as a time-sensitive lead until primary/off-platform receipts are checked."
        )
        if not x_post_assessment.get("has_timestamp"):
            flags.append("X news post lacks a clear timestamp/time zone for the reported event.")
        if not x_post_assessment.get("has_non_social_link"):
            flags.append("X news post lacks a non-social source link; watch for repost-chain drift.")
        if x_post_assessment.get("weak_chain_markers", 0) > 0:
            flags.append("X news post uses unconfirmed/rumor-chain language; seek independent receipts.")
        if x_post_assessment.get("engagement_bait_markers", 0) > 0:
            flags.append("X news post includes engagement-bait cues; separate reporting from spread incentives.")
    if language_note:
        flags.append(language_note)
    if _custody_uncertainty_warning_applies(
        declared_st, inferred_st, effective_st,
        bool(resolve_notes.get("inferred_primary_gated")),
    ):
        # Arch review 2026-11-04: an inferred PRIMARY with no first-party
        # evidence is custody-uncertain, not "trusted at low confidence".
        # Arch ruling 2026-12-03 §1: the decision table above decides
        # whether the warning applies — uncertainty (missing/form
        # declaration, gate the sole determinant) and disagreement
        # (high-trust declaration claiming unevidenced origin) both
        # warn; a settled non-origin declaration that the effective
        # type agrees with does not.
        flags.append(
            "Source custody uncertain: available evidence does not establish "
            "that this publisher originated the claim. Treat as a lead pending verification."
        )
    if hosted_ownership_uncertain:
        # Arch objection 2026-11-05 (v1.8.2) + Arch notes 2026-11-06
        # (v1.8.3): a document that behaves like a first-party release
        # artifact but whose ownership is not independently established
        # must not certify itself. The flag names both facts — the
        # namespace match (or mismatch) AND why that does not verify
        # ownership — so a reader can see the trust distinction instead
        # of a bare "uncertain".
        flags.append(
            "Hosted release artifact claims first-party ownership "
            f"(candidate: {hosted_candidate_reason}) but ownership is not "
            f"independently established (namespace "
            f"{'matched' if hosted_namespace_matched else 'did not match'}: "
            f"{hosted_namespace_reason}; {hosted_verified_reason}). "
            "Candidate primary source with uncertain ownership — treat as "
            "a lead pending verification."
        )
    # v1.8.10 (RC10, runs 23-24): the flag fires only when declared
    # and inferred actually DISAGREE — the old condition never
    # compared them, so "Declared source_type='secondary' contradicts
    # inferred='secondary'" fired on agreement.
    if st_confidence < 0.50 and declared_st not in ("auto", "unknown", "") and declared_st != inferred_st and not genre_mismatch and not receipt and not (declared_st in _ROLE_TYPES and inferred_st in _OPINION_TYPES):
        flags.append(
            f"Declared source_type='{declared_st}' contradicts inferred='{inferred_st}'. "
            f"Custody is discounted for the contradiction; treat as a lead pending verification."
        )
    # RC11 (F1): when the caller declares a source type, a
    # high-confidence "unknown" inference is itself a contradiction
    # — flag it, and let the declared type stand unless there is
    # positive evidence against it. Scoped to declared secondaries:
    # a declared high-trust type already carries its own uncertainty
    # machinery (hosted-candidacy cap, anchor predicate), and the
    # pinned clean-anchor case (declared primary, inferred unknown,
    # no flags) must stay flag-free.
    if (declared_st in ("secondary", "secondary_market_article", "news_article", "tertiary")
            and inferred_st == "unknown" and st_confidence >= 0.70 and not receipt):
        flags.append(
            f"Declared source_type='{declared_st}' stands, but the text carries no signal confirming it "
            f"(inferred 'unknown' at confidence {st_confidence:.2f}) — a high-confidence 'unknown' "
            f"inference against a declared type is itself a contradiction; treat custody as unconfirmed."
        )
    if genre_mismatch:
        # The flag names the deciding evidence (genre + why the
        # first-party exemption did not apply) instead of vague "cues".
        flags.append(
            f"Declared high-trust source type ('{declared_st}') conflicts with "
            f"genre '{source_genre}' (secondary-reporting signals); first-party "
            f"exemption did not apply: {resolve_notes.get('exemption_reason', 'unknown')}. "
            f"Effective type downgraded to '{effective_st}'."
        )

    # Verdict and recommended_action
    if attack_hits >= 1 and pressure >= 0.55:
        verdict, recommended_action = "manipulation + attack language — reject as evidence", "reject"
    elif manipulation_risk >= 0.65:
        verdict, recommended_action = "high-pressure / low-trust — do not pass forward without receipts", "drop"
    elif (
        effective_st in ("primary", "first_hand", "regulatory_filing")
        and custody >= 0.70
        and not genre_mismatch
        and st_confidence >= 0.70
        and manipulation_risk < 0.35
        and not re.search(
            r"\b(anonymous|unnamed|source familiar|people are saying|rumor)\b",
            raw, re.I,
        )
    ):
        # Anchor-grade primary (Arch design note 2026-11-01): a clean
        # primary source earns "use_as_anchor" — suitable to anchor the
        # evidence chain for the claim it directly supports. Custody is
        # proximity, not proof of truth, so this is deliberately NOT an
        # overall-confidence gate: custody and epistemic confidence are
        # separate axes, and overall is not consulted here.
        # Operationalization of Arch's conditions:
        #   custody PRIMARY     -> effective type in the primary-grade family
        #   identity verified   -> st_confidence >= 0.70 (not a laundered label)
        #                          AND no anonymous/rumor sourcing language:
        #                          a "primary" that talks like a rumor has
        #                          not verified its provenance
        #   no material flags   -> no genre mismatch, no contradiction flag
        #                          (st_confidence >= 0.70 subsumes the latter)
        #   no contradiction    -> manipulation_risk < 0.35 (same bar as below)
        #   claim actually present + scope/version/date appropriate
        #                       -> the CALLER's check when anchoring a
        #                       specific claim; analyze() sees documents,
        #                       not claims, so it cannot verify them.
        verdict, recommended_action = (
            "primary source — suitable to anchor the evidence chain for the claim "
            "it directly supports; custody is proximity, not proof of truth",
            "use_as_anchor",
        )
    elif (overall >= 0.70 or (overall >= 0.62 and custody >= 0.85)) \
            and custody >= 0.70 and manipulation_risk < 0.35:
        # Calibration fix (2026-10-22): the flat 0.70 overall bar made
        # verify_primary unreachable in practice — density-normalized signal
        # scoring keeps even textbook-grade primary texts (trial abstracts with
        # n, CIs, p-values, registration, DOI) in the 0.60-0.68 band. The
        # 0.62 + custody>=0.85 path lets exceptional, cleanly-scored custody
        # compensate. Manipulation_risk and the custody floor still gate, so
        # confident scams and clean-wrapper hype stay out (see pinned issue #1).
        verdict, recommended_action = "usable signal — still verify key claims at the primary source", "verify_primary"
    elif overall >= 0.50:
        verdict, recommended_action = "mixed signal — read, verify, and separate facts from framing", "treat_as_lead"
    elif certainty_bias >= 0.50 or unanchored_n > anchored_n:
        verdict, recommended_action = "claims outpace support — request receipts", "seek_receipts"
    else:
        # Custody and confidence are separate axes (Arch design note
        # 2026-11-01): a thin-signal document with solid custody must never
        # be described as "weak custody" merely because it fell through to
        # this branch.
        if custody >= 0.70:
            verdict, recommended_action = "thin signal despite solid custody — useful as a lead, not evidence", "treat_as_lead"
        else:
            verdict, recommended_action = "weak custody or noisy frame — useful as a lead, not evidence", "treat_as_lead"

    # Cap for secondary market articles — cannot earn verify_primary
    if (
        source_genre in _FINANCIAL_SECONDARY_GENRES
        and effective_st in ("secondary", "secondary_market_article", "news_article")
        and recommended_action == "verify_primary"
    ):
        recommended_action = "treat_as_lead"
        verdict = "secondary market source — treat as lead, verify at primary data source"
    if x_post_assessment:
        receipt_score = x_post_assessment.get("receipt_score", 0.0)
        weak_chain_hits = x_post_assessment.get("weak_chain_markers", 0)
        bait_hits = x_post_assessment.get("engagement_bait_markers", 0)
        if recommended_action in ("verify_primary", "use_as_anchor"):
            # Social custody is not anchor-grade without off-platform
            # confirmation — same reason verify_primary is capped here.
            recommended_action = "treat_as_lead"
            verdict = "X news post with some receipts - treat as lead, verify off-platform before repeating"
        if receipt_score < 0.35 and (weak_chain_hits or bait_hits or certainty_bias >= 0.45):
            recommended_action = "seek_receipts"
            verdict = "X news post claims outpace receipts - verify before passing forward"

    # The language layer is a conservative guardrail. It may lower trust when
    # it sees lexical or paragraph-level risk, but it never upgrades the richer
    # custody-aware verdict produced above.
    language_guardrail_action = ""
    if language_assessment:
        # Guardrail-internal comparison ONLY (Arch design note 2026-11-01):
        # the six actions are different next moves, not points on one
        # confidence scale, and no numerical ordering is imposed on the
        # enum itself. The language layer's vocabulary tops out at
        # verify_primary, so that value means "no language objection" —
        # it must NOT displace an anchor-grade custody verdict. Only a
        # strictly more cautious language action (treat_as_lead or worse)
        # downgrades an anchor. The guardrail never upgrades anything TO
        # use_as_anchor: the language layer never returns it.
        action_rank = {
            "use_as_anchor": 0,
            "verify_primary": 0,
            "treat_as_lead": 1,
            "seek_receipts": 2,
            "drop": 3,
            "reject": 4,
        }
        language_action = language_assessment.get("recommended_action", "treat_as_lead")
        if action_rank.get(language_action, 1) > action_rank.get(recommended_action, 1):
            language_guardrail_action = language_action
            recommended_action = language_action
            verdict = (
                "language-aware guardrail lowered trust — inspect the language assessment "
                "and seek receipts before passing this text forward"
            )
            flags.append(
                f"Language-aware guardrail selected '{language_action}' based on "
                "declared-language lexical or paragraph-level risk."
            )

    if summary_copy and recommended_action in ("verify_primary", "use_as_anchor"):
        recommended_action = "treat_as_lead"
        verdict = "Submitted text describes itself as a summary. Inspect the original for the claim."
        flags.append(verdict)
    if (source_genre == "official_release" and effective_st == "primary"
            and language_guardrail_action == "treat_as_lead" and word_count < 100 and not receipt):
        flags.append("Short primary release: check the exact passage against the dated publisher copy.")
    if receipt:
        flags.append(LABELS[receipt["status"]])
        if recommended_action in ("verify_primary", "use_as_anchor"):
            recommended_action = "treat_as_lead"
            verdict = LABELS[receipt["status"]]

    # Dynamic follow-up questions. Two-stage custody-aware (Arch
    # review 2026-11-05, v1.8.1): a VERIFIED primary gets dates/scope/
    # versions questions; a doc that CLAIMS primary status but whose
    # custody is still uncertain gets a custody question — what evidence
    # would establish its authorship or authority. A document claiming
    # to be the original source is never asked where the original source
    # is. Declaration is never proof of custody: the verified bar is
    # the same st_confidence >= 0.70 the anchor predicate uses, with
    # no genre mismatch.
    primary_verified = (
        effective_st in ("primary", "first_hand", "regulatory_filing")
        and st_confidence >= 0.70
        and not genre_mismatch
    )
    questions = []
    if primary_verified:
        questions.append(
            "What implementation dates, scope limits, or superseding versions apply to this claim?"
        )
    elif declared_st in _HIGH_TRUST_TYPES:
        # v1.8.6, P4: asking an apparent originator "what evidence
        # would establish that this publisher originated the claim"
        # is the wrong question — the document already speaks in the
        # originator's voice (a first-party announcement, first-person
        # research, or a hosted release artifact). Ask instead what
        # independent receipt would authenticate that authorship.
        apparent_originator = bool(
            _speaks_as_originator(raw)
            or hosted_candidate
        )
        if apparent_originator:
            questions.append(
                "What independent receipt would authenticate this "
                "publisher's authorship — a verified-organization "
                "record, an official link retrieved through a trusted "
                "channel, or corroboration from a second source?"
            )
        else:
            questions.append(
                "What evidence would establish that this publisher originated the claim — "
                "authorship, ownership, or an official link to the source?"
            )
    else:
        questions.append("What is the closest primary source for the main claim?")
    # v1.8.7, B3: the generic follow-ups are only emitted when the doc
    # actually carries claim content to point at — a sentence with a
    # specific anchor (number/unit/date/proper-noun pair) or an evidence
    # marker. A doc with no checkable claim content keeps the custody
    # question and the score-wired questions below; a generic question
    # whose subject ("this claim", "this framing") has no referent in
    # the doc's claims is skipped rather than emitted.
    has_claim_content = any(
        SPECIFICITY.search(s) or EVIDENCE_MARKERS.search(s) for s in sentences
    )
    if has_claim_content:
        questions.extend([
            "Who benefits if this framing is believed?",
            "What would change my mind if this claim were wrong?",
            "Which claims are observed facts vs interpretation vs speculation?",
        ])
    if certainty_bias > 0.45:
        questions.append("Why is the author so certain, and what uncertainty is missing?")
    if custody < 0.50:
        questions.append("Can I trace this to a named witness, raw document, dataset, or recording?")
    if pressure > 0.50:
        questions.append("What emotion is this trying to produce before I can inspect it?")
    if unanchored_n > anchored_n and (anchored_n + unanchored_n) > 0:
        questions.append("Which evidence terms here are actually backed by a number, link, or named source?")
    if bias_risk > 0.35:
        questions.append("Who profits if this framing spreads?")
    if attack_hits:
        questions.append("Strip the attack language; does the underlying argument still stand?")
    # v1.8.7, B2: only ask the quote-attribution question when an
    # attributed quote actually exists — attribution strictly between 0
    # and 0.5. A bare QUOTE_PAT match with no attribution (attribution
    # == 0) gets no question; nor does a fully attributed set.
    if 0 < attribution < 0.5:
        questions.append("The quotes here — who actually said them, when, and on what record?")
    if x_post_assessment:
        questions.extend([
            "Can I find the same claim in an official statement, named wire report, court record, or raw recording?",
            "Is this the original post/source, or a repost/screenshot/quote-post chain?",
            "What exact time and time zone does the claimed event or confirmation refer to?",
        ])
        if not x_post_assessment.get("has_non_social_link"):
            questions.append("What non-social link would confirm this without relying on X engagement signals?")

    scores = Scores(
        signal=round(signal, 3),
        noise=round(noise, 3),
        pressure=round(pressure, 3),
        source_custody=round(custody, 3),
        source_custody_raw=round(custody_raw, 3),
        source_custody_adjusted=round(custody, 3),
        certainty_bias=round(certainty_bias, 3),
        specificity=round(specificity, 3),
        evidence=round(evidence, 3),
        attribution=round(attribution, 3),
        bias_risk=round(bias_risk, 3),
        manipulation_risk=round(manipulation_risk, 3),
        certainty_to_evidence_gap=round(certainty_to_evidence_gap, 3),
        internal_coherence=internal_coherence,
        overall_confidence=round(overall, 3),
    )
    warning_level = custody_warning_level(custody, st_confidence, declared_st)
    triage_summary = build_triage_summary(
        custody_warning=warning_level,
        certainty_bias=certainty_bias,
        pressure=pressure,
        attack_hits=attack_hits,
        anchored_n=anchored_n,
        unanchored_n=unanchored_n,
        action=recommended_action,
    )
    if language_guardrail_action:
        triage_summary = (
            f"Language-aware guardrail selected "
            f"{language_guardrail_action.replace('_', ' ')}; inspect lexical and "
            "paragraph-level risk before passing this text forward."
        )
    # Hosted-artifact first-party evidence (v1.8.1, gap 1; split into
    # candidate + verified ownership in v1.8.2; namespace match split
    # out as its own recorded fact in v1.8.3), computed once above
    # and reused here: the custody breakdown needs it for
    # primary_source_present, and the signal brief needs to know
    # whether the doc was downgraded (see the no-cue sentinel).
    # Only the VERIFIED pair fires primary_source_present; a candidate
    # whose ownership is not established never certifies itself — and
    # a namespace match alone is not verification, so the Baidu card
    # (namespace matched, ownership unverified) is a candidate here
    # too until a trusted mechanism exists.
    hosted_first_party = hosted_verified
    if hosted_verified:
        hosted_reason = (
            f"hosted release artifact: {hosted_candidate_reason}; "
            "namespace matched: "
            f"{hosted_namespace_reason}; ownership independently "
            f"established: {hosted_verified_reason}"
        )
    elif hosted_candidate:
        hosted_reason = (
            f"hosted artifact candidate ({hosted_candidate_reason}); "
            "namespace "
            f"{'matched' if hosted_namespace_matched else 'did not match'}: "
            f"{hosted_namespace_reason}; ownership not independently "
            f"established: {hosted_verified_reason}"
        )
    else:
        hosted_reason = hosted_candidate_reason
    hosted_ownership_status = (
        "verified" if hosted_verified
        else "candidate_uncertain" if hosted_candidate
        else "none"
    )
    # Source-URL provenance (v1.8.3, Arch notes 2026-11-06): the Sieve
    # has no authenticated retrieval path — every source_url it sees
    # was supplied by the API caller alongside the text. A namespace
    # match on a caller-supplied URL is a consistency check between
    # two caller-supplied values, never authenticated retrieval
    # evidence. Record the provenance so no output can silently
    # present it as the latter.
    source_url_provenance = "caller_supplied" if source_url else "none"
    # A consequential custody change: a declared high-trust type that
    # was not kept at full confidence, or a genre mismatch. The signal
    # brief must not accept an empty key_signals list in that case
    # (Arch review 2026-11-05): if no supporting cue exists, it must
    # say so rather than manufacture certainty.
    custody_downgraded = bool(genre_mismatch) or (
        declared_st in _HIGH_TRUST_TYPES and st_confidence < 0.50
    )
    # Phase 1.2 enrichment (requires signal_extract.py)
    custody_breakdown: Dict = {}
    evidence_shape_data: Dict = {}
    signal_brief: Dict = {}
    # v1.8.6, P1/P3: the claimed publisher and the hosting
    # namespace are recorded as separate facts, so a reader can see
    # the claim, the location, and the (absent) verification side by
    # side instead of the system forcing them to agree.
    # v1.8.8, Fix 2: the claimed publisher comes from the feed's own
    # declaration, never from a word mined out of the body. The
    # caller-declared source_name ("<Publisher> — <Title>") is read
    # first; then the pipeline feed header in the text (PRIMARY SOURCE
    # / COVERAGE / Source: ...); otherwise the publisher is UNKNOWN,
    # with a reason — a body mention ('cloud', 'antigravity', 'aa')
    # must never become the claimed publisher. The body-mined orgs
    # are still recorded separately, as mentioned organizations, and
    # the byline is its own field. (The hosted-artifact candidacy
    # below still uses _extract_claimed_org's authorship
    # constructions — that is a different question, about whether the
    # document behaves like a first-party artifact, not who published
    # it — and is untouched.)
    feed_declared_publisher = _feed_declared_org(source_name)
    header_publisher_org = _header_claimed_org(raw)
    if feed_declared_publisher:
        claimed_publisher_org = feed_declared_publisher
        claimed_publisher_org_reason = "feed-declared publisher (source name)"
    elif header_publisher_org:
        claimed_publisher_org = header_publisher_org
        claimed_publisher_org_reason = "feed header in text"
    else:
        claimed_publisher_org = None
        claimed_publisher_org_reason = "no publisher declared in feed header or source name"
    organizations_mentioned = _mentioned_orgs(raw)
    byline = _byline_name(raw)
    hosting_namespace = _hosting_namespace(source_url)
    if _EXTRACT_AVAILABLE:
        custody_breakdown = build_custody_breakdown(
            raw, source_genre, effective_st, source_url, st_confidence,
            hosted_first_party=hosted_first_party,
            hosted_reason=hosted_reason,
            hosted_candidate=hosted_candidate,
            hosted_namespace_matched=hosted_namespace_matched,
            hosted_ownership_status=hosted_ownership_status,
            hosted_ownership_reason=hosted_reason,
            source_url_provenance=source_url_provenance,
            claimed_publisher_org=claimed_publisher_org,
            claimed_publisher_org_reason=claimed_publisher_org_reason,
            feed_declared_publisher=feed_declared_publisher or None,
            organizations_mentioned=organizations_mentioned,
            byline=byline,
            hosting_namespace=hosting_namespace,
            speaks_as_originator=_speaks_as_originator(raw),
        )
        evidence_shape_data = build_evidence_shape(
            raw, sentences, anchored_n, unanchored_n
        )
        signal_brief = extract_signal_brief(
            raw, source_genre, effective_st, source_url,
            custody_downgraded=custody_downgraded,
        )

    # v1.8.7, B2: an anchor verdict must never display without a plain
    # distinction between document proximity / first-person declaration
    # and authenticated origin. When the origin is not independently
    # authenticated — primary_source_present is False (no primary link
    # in the text and no verified hosted first-party artifact, i.e.
    # hosted ownership not verified) — the anchor verdict and the
    # triage summary both carry the distinction in plain words.
    # (Uses the fields already computed above; no new verification.)
    if custody_breakdown:
        _origin_authenticated = bool(custody_breakdown.get("primary_source_present"))
    else:
        _origin_authenticated = bool(hosted_verified or re.search(
            r"https?://(?:sec\.gov|sedarplus|sedar\.com|edgar|doi\.org|arxiv\.org|pubmed)",
            raw.lower(),
        ))
    if recommended_action == "use_as_anchor" and not _origin_authenticated:
        _origin_note = "primary origin claimed, not independently authenticated"
        verdict = f"{verdict} ({_origin_note})"
        triage_summary = f"{triage_summary} {_origin_note.capitalize()}."
    if sponsorship["present"]:
        # v1.8.9 (run-20 gap 11b): footer disclosure rides the triage
        # summary as a directional-bias note, not a score.
        _sp_org = f" ({sponsorship['org']})" if sponsorship["org"] else ""
        triage_summary = (
            f"{triage_summary} Sponsorship disclosure in the footer "
            f"({sponsorship['kind']}{_sp_org}): directional-bias signal — "
            "the piece's claims are positioned, not neutral information."
        )

    if receipt:
        triage_summary += " " + LABELS[receipt["status"]]
        custody_breakdown["passage_status"] = receipt["status"]
        if receipt["status"] == "matched_release_excerpt":
            custody_breakdown["primary_source_present"] = True
            custody_breakdown["primary_origin_status"] = "matched_publisher_passage"
        elif effective_st == "unknown":
            custody_breakdown["primary_source_present"] = False
            custody_breakdown["primary_origin_status"] = "unresolved"

    assessment = Assessment(
        source_name=source_name,
        source_type=effective_st,
        declared_source_type=declared_st,
        inferred_source_type=inferred_st,
        source_type_confidence=round(st_confidence, 3),
        source_url=source_url,
        word_count=word_count,
        language_note=language_note,
        language=language_routing,
        language_assessment=language_assessment,
        verdict=verdict,
        recommended_action=recommended_action,
        triage_summary=triage_summary,
        scores=scores,
        confidence_band={"low": round(confidence_low, 3), "high": round(confidence_high, 3)},
        custody_label=custody_label,
        custody_warning_level=warning_level,
        evidence_breakdown={"anchored": anchored_n, "unanchored": unanchored_n},
        flags=flags,
        evidence_clues=evidence_snips + custody_clues,
        pressure_clues=snippets_for(HYPE, raw, 3) + snippets_for(URGENCY, raw, 3) + snippets_for(CERTAINTY, raw, 3),
        questions_to_ask=questions,
        ai_instruction=(
            "Use this as heuristic triage only. The verdict is not truth. "
            "For any consequential claim: seek primary sources, separate observation "
            "from interpretation, preserve uncertainty labels, and prefer the "
            "confidence_band over the single overall_confidence value."
            + (
                " Language layer: "
                + language_assessment.get("ai_instruction", "")
                if language_assessment else ""
            )
        ),
        source_genre=source_genre,
        custody_breakdown=custody_breakdown,
        evidence_shape=evidence_shape_data,
        signal_brief=signal_brief,
        # RC11 (B2): one source of truth — the top-level list IS the
        # brief's list, not a second minting pass.
        key_signals=list(signal_brief.get("key_signals", [])) if signal_brief else [],
        x_post_assessment=x_post_assessment,
        sponsorship_disclosure=sponsorship,
    )
    result = asdict(assessment)
    # RC11 maintenance (Dec 3, 2026): the claimed publisher is also
    # exposed at the top level of the analyze result, sourced from the
    # custody breakdown, null when unavailable — so every response
    # path that surfaces the result (the v1 envelope and the legacy
    # raw-result endpoint) carries the same value as the nested field.
    result["claimed_publisher_org"] = custody_breakdown.get("claimed_publisher_org")
    # Gaps build 2026-12-10 (run-40/41 byline): the byline is also
    # exposed at the top level, same precedent as
    # claimed_publisher_org above (RC11 maintenance, Dec 3, 2026) —
    # so every response path that surfaces the result carries the
    # same value as the nested custody-breakdown field instead of
    # silently dropping it.
    result["byline"] = custody_breakdown.get("byline")
    if economic_claims:
        result["statistical_claims"] = economic_claims
    if receipt:
        result["passage_evidence"] = {**receipt, "summary": LABELS[receipt["status"]]}
    try:
        from signal_compare import headline_diagnostic
    except ModuleNotFoundError as exc:
        if exc.name != "signal_compare":
            raise
        headline = []
    else:
        headline = headline_diagnostic(raw, source_name)
    if headline:
        result["headline_weighting"] = headline
    if _disclosure_bump or "sponsored" in raw.lower():
        result["bias_adjustment"] = {
            "trigger": "footer_disclosure" if _disclosure_bump else "legacy_sponsored_text_marker",
            "bias_risk_increment_before_clipping": 0.12,
            "maximum_unrounded_overall_decrease_from_increment": 0.0072,
            "calibration": "provisional; caps and rounding affect displayed scores"}
    return result

# ---------------------------------------------------------------------------
# Pretty report (CLI / human)
# ---------------------------------------------------------------------------

def pretty_report(result: Dict) -> str:
    s = result["scores"]
    band = result["confidence_band"]
    eb = result["evidence_breakdown"]
    sep = "=" * 66
    lines = [sep, "SIGNAL SIEVE -- heuristic receipt check", sep]
    lines.append(f"Triage         : {result['triage_summary']}")
    lines.append("")
    lines.append(f"Verdict        : {result['verdict']}")
    lines.append(f"Action         : {result['recommended_action']}")
    lines.append(f"Custody        : {result['custody_label']} [{result['custody_warning_level']}]")
    lines.append(
        f"Source type    : effective={result['source_type']} "
        f"declared={result['declared_source_type']} "
        f"inferred={result['inferred_source_type']} "
        f"confidence={result['source_type_confidence']:.2f}"
    )
    lines.append(f"Words          : {result['word_count']}")
    lines.append(f"Confidence band: low={band['low']:.2f}  high={band['high']:.2f}")
    lines.append(f"Evidence       : anchored={eb['anchored']}  unanchored={eb['unanchored']}")
    if result.get("language_note"):
        lines.append(f"Language note  : {result['language_note']}")
    lines.append("")
    lines.append("Scores 0-1 (gap is -1..1):")
    for k in [
        "signal", "noise", "pressure", "source_custody",
        "certainty_bias", "evidence", "attribution",
        "internal_coherence", "manipulation_risk",
        "certainty_to_evidence_gap", "overall_confidence",
    ]:
        lines.append(f"  {k:28s} {s[k]:.3f}")
    if result["flags"]:
        lines.append("\nFlags:")
        for f in result["flags"]:
            lines.append(f"  - {f}")
    if result["evidence_clues"]:
        lines.append("\nEvidence / source clues:")
        for e in result["evidence_clues"][:6]:
            lines.append(f"  - {e}")
    if result["pressure_clues"]:
        lines.append("\nPressure / certainty clues:")
        for p in result["pressure_clues"][:6]:
            lines.append(f"  - {p}")
    lines.append("\nQuestions to ask:")
    for q in result["questions_to_ask"]:
        lines.append(f"  - {q}")

    # Evidence shape (Phase 1.2)
    es = result.get("evidence_shape", {})
    if es:
        lines.append("\nEvidence shape:")
        named = es.get("named_sources", [])
        lines.append(f"  {'Local numbers':22s}: {es.get('local_numeric_anchors', '?')}")
        lines.append(f"  {'Named data source':22s}: {'yes — ' + ', '.join(named) if named else 'none'}")
        lines.append(f"  {'Primary data linked':22s}: {'yes' if es.get('primary_links_present') else 'no'}")
        lines.append(f"  {'External receipts':22s}: {es.get('external_receipts', '?')}")
        lines.append(f"  {'Caveats present':22s}: {'yes' if es.get('source_caveats_present') else 'no'}")

    # Signal brief (Phase 1.2)
    sb = result.get("signal_brief", {})
    if sb:
        lines.append(f"\nSIGNAL BRIEF")
        lines.append("-" * 50)
        genre_label = (result.get("source_genre") or sb.get("genre", "?")).replace("_", " ").title()
        st_label    = (sb.get("source_type") or result.get("source_type") or "?").replace("_", " ").title()
        lines.append(f"Genre        : {genre_label}")
        lines.append(f"Source type  : {st_label}")
        pdn = sb.get("primary_data_named", [])
        if pdn:
            verified = "verified" if sb.get("primary_data_verified") else "named, not verified by this run"
            lines.append(f"Primary data : {', '.join(pdn)} — {verified}")
        for section_key, label in (
            ("key_signals",              "KEY SIGNALS"),
            ("source_caveats",           "SOURCE CAVEATS"),
            ("interpretation_or_framing","INTERPRETATION / FRAMING"),
            ("missing_receipts",         "MISSING RECEIPTS"),
            ("do_not_pass_forward_as",   "DO NOT PASS FORWARD AS"),
            ("follow_up_sources",        "FOLLOW-UP SOURCES TO CHECK"),
        ):
            items = sb.get(section_key, [])
            if items:
                lines.append(f"\n{label}")
                for item in items:
                    lines.append(f"  • {item}")

    lines.append("\n" + result["ai_instruction"])
    if result.get("passage_evidence"):
        lines.append(result["passage_evidence"]["summary"])
    for row in result.get("statistical_claims", []):
        lines.append(f"{row['measure']} · {row['kind']} · {row['value']} {row['unit']} · {row['period'] or 'period unspecified'}")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Demo cases
# ---------------------------------------------------------------------------

DEMO_CASES = [
    (
        "clear hype / social",
        "BREAKTHROUGH miracle discovery proves doctors were wrong all along. "
        "Experts hate this one weird trick. They don't want you to know about this hidden truth. "
        "Act now before it is banned. Share this before it gets deleted! "
        "No dataset, no method, no named source -- but mainstream media won't tell you. "
        "Wake up. The science is settled. Final warning.",
        "social",
    ),
    (
        "evidence-word salad (adversarial)",
        "According to peer-reviewed research with n=10000 participants, "
        "sample size and methodology in the appendix, the dataset clearly "
        "proves that this miracle compound definitely cures everything. "
        "Trust me. The science is settled.",
        "primary",
    ),
    (
        "hedged analytical / opinion",
        "There is a reasonable case that AI development may proceed faster "
        "than current regulation can adapt. Some labs publish capabilities "
        "reports; others remain opaque. According to the Stanford AI Index 2024, "
        "training compute roughly doubles every six months, though the "
        "methodology notes selection bias. A counterpoint: economic gravity "
        "tends to slow disruptive technologies.",
        "opinion",
    ),
    (
        "strong primary source",
        "The Q3 2024 SEC 10-Q filing for Acme Corp (filed November 4, 2024) "
        "reports revenue of $1.2 billion, up 8% year-over-year. The methodology "
        "section in the supplementary appendix details the n=4892 customer cohort. "
        "Sample size and confidence intervals are provided. Direct quote from CFO "
        'Jane Doe said: \u201cWe see headwinds in Q4 due to FX exposure.\u201d '
        "See https://www.sec.gov/edgar for the filing.",
        "primary",
    ),
]

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    # Reconfigure stdout for UTF-8 on Windows to handle any non-ASCII in source text
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Signal/noise + source-custody heuristic assessor")
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--text", help="Text to analyze")
    src.add_argument("--file", help="Path to text file")
    src.add_argument("--stdin", action="store_true", help="Read text from stdin")
    ap.add_argument(
        "--source-type", default="auto",
        help="auto|first_hand|primary|official|expert|secondary|tertiary|anonymous|social|opinion|unknown",
    )
    ap.add_argument("--source-name", default="unknown", help="Name of source / publication / person")
    ap.add_argument("--source-url", default="", help="URL if available")
    ap.add_argument(
        "--language", default="en",
        help="Declared language: en (reference), es (starter), or another code for structural-only mode",
    )
    ap.add_argument("--pretty", action="store_true", help="Print human-readable report")
    ap.add_argument("--json", action="store_true", help="Print JSON (default if --pretty not used)")
    ap.add_argument("--demo", action="store_true", help="Run demo samples spanning the verdict range")
    args = ap.parse_args()

    if args.demo:
        for label, text, st in DEMO_CASES:
            print(f"\n>>> DEMO: {label}  (source_type={st})")
            res = analyze(text, source_type=st, source_name=f"demo: {label}")
            if args.json and not args.pretty:
                print(json.dumps(res, indent=2, ensure_ascii=False))
            else:
                print(pretty_report(res))
        return

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
    elif args.stdin:
        text = sys.stdin.read()
    else:
        text = args.text or ""

    if not text.strip():
        ap.error("Provide --text, --file, --stdin, or --demo")

    result = analyze(
        text,
        source_type=args.source_type,
        source_name=args.source_name,
        source_url=args.source_url,
        language=args.language,
    )
    if args.pretty:
        print(pretty_report(result))
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

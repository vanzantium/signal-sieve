"""
signal_compare.py — cross-document numeric claim extraction and comparison.

Philosophy: extract the minimum invariant representation needed for cross-
reference. Each claim is normalized to a canonical entity key so claims across
documents can be matched even when they use different surface forms
(e.g. "10-Year Treasury Yield: 4.61%" and "10yr Treasury: 4.61%").

Engineering principle (Arch review 2026-11-05, v1.8.1):
Extract -> Identify -> Contextualize -> Compare -> Recommend. Each stage
preserves the evidence supporting its decisions. Recognizing a pattern is
not establishing what the pattern represents: a number means nothing
without its relationship to a measurement, a word does not identify an
entity without context, and a recommendation is not justified merely
because an entity extractor produced a name.

Comparator identity (Sieve gap 2026-11-06, v1.8.5): a benchmark claim is
benchmark + variant + version + shot + metric + score + unit. A bare
entity name is not an identity — "SWE-bench Pro" and "SWE-bench
Verified" are different benchmarks that happen to share a family name,
and pricing tiers (input / output / cached / per-task) are different
claims. Differing versions, shots, or variants block comparison with a
visible note instead of manufacturing a conflict; the same claim
(same benchmark + variant + version + shot + unit + value) present in
two or more docs aligns.

Zero external dependencies.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# ── Entity normalization map ──────────────────────────────────────────────────
# (pattern, canonical_key, display_label)
# Order matters: more specific patterns must precede more general ones.
_ENTITY_KEY_MAP: List[Tuple[re.Pattern, str, str]] = [
    # Treasury yields — ordered long→short to avoid partial matches
    (re.compile(r"\b30[-\s]?y(?:ear|r)(?:\s+(?:treasury|T(?:reasury)?))?", re.I),
     "30yr-treasury-yield",  "30-Year Treasury Yield"),
    (re.compile(r"\b10[-\s]?y(?:ear|r)(?:\s+(?:treasury|T(?:reasury)?))?", re.I),
     "10yr-treasury-yield",  "10-Year Treasury Yield"),
    (re.compile(r"\b5[-\s]?y(?:ear|r)(?:\s+(?:treasury|T(?:reasury)?))?", re.I),
     "5yr-treasury-yield",   "5-Year Treasury Yield"),
    (re.compile(r"\b2[-\s]?y(?:ear|r)(?:\s+(?:treasury|T(?:reasury)?))?", re.I),
     "2yr-treasury-yield",   "2-Year Treasury Yield"),
    # Equity indices
    (re.compile(r"\bS&P\s*500\b",                              re.I), "sp500",       "S&P 500"),
    (re.compile(r"\bNasdaq(?:\s+Composite)?\b",                re.I), "nasdaq",      "Nasdaq Composite"),
    (re.compile(r"\bDow(?:\s+Jones(?:\s+Industrial(?:\s+Avg(?:erage)?)?)?)?\b|\bDJIA\b", re.I),
     "dow", "Dow Jones"),
    (re.compile(r"\bRussell\s+2000\b",                         re.I), "russell2000", "Russell 2000"),
    # Commodities (Brent before generic "crude" to avoid mis-keying)
    (re.compile(r"\bBrent(?:\s+crude)?\b",                     re.I), "brent-crude", "Brent Crude"),
    (re.compile(r"\bWTI(?:\s+crude)?\b",                       re.I), "wti-crude",   "WTI Crude"),
    (re.compile(r"\bGold\b",                                   re.I), "gold",        "Gold"),
    # Volatility / currency
    (re.compile(r"\bVIX\b",                                    re.I), "vix",         "VIX"),
    (re.compile(r"\bDXY\b|\bDollar\s+Index\b|U\.S\.\s+Dollar\s+Index", re.I), "dxy", "US Dollar Index"),
    (re.compile(r"\bUSD[/]EUR\b|\bEUR[/]USD\b",               re.I), "eur-usd",     "EUR/USD"),
    (re.compile(r"\bUSD[/]JPY\b|\bJPY[/]USD\b",               re.I), "usd-jpy",     "USD/JPY"),
    # Macro indicators
    (re.compile(r"\bCPI\b",                                    re.I), "cpi",         "CPI"),
    (re.compile(r"\bPPI\b",                                    re.I), "ppi",         "PPI"),
    (re.compile(r"\bPCE\b",                                    re.I), "pce",         "PCE"),
    (re.compile(r"\bPMI\b",                                    re.I), "pmi",         "PMI"),
    (re.compile(r"\bGDP\b",                                    re.I), "gdp",         "GDP"),
    # Benchmark scores (Sieve gap 2026-10-31: benchmark-style numerics were
    # invisible to the market-only map). MMLU-Pro precedes MMLU so the
    # longer name wins; same order rule as the Treasury yields above.
    # GDPx precedes GDP for the same reason (Arch review 2026-11-04):
    # "GDPx" must key as its own benchmark, never collapse to "GDP".
    (re.compile(r"\bGPQA(?:\s+Diamond)?\b",                 re.I), "gpqa",        "GPQA"),
    (re.compile(r"\bSWE[-\s]?bench(?:\s+Verified)?\b",       re.I), "swe-bench",   "SWE-bench"),
    (re.compile(r"\bHumanEval(?:\+)?\b",                     re.I), "humaneval",   "HumanEval"),
    (re.compile(r"\bMMLU[-\s]?Pro\b",                        re.I), "mmlu-pro",    "MMLU-Pro"),
    (re.compile(r"\bMMLU\b",                                 re.I), "mmlu",        "MMLU"),
    (re.compile(r"\bMMMU\b",                                 re.I), "mmmu",        "MMMU"),
    (re.compile(r"\bAIME(?:\d{2})?\b",                      re.I), "aime",        "AIME"),
    # RC11 (run-28 gap 2): BFCL/FCL v4 — the GigaChat 4 function-calling
    # score (79.55 vs 73.28) never met across docs because the name was
    # unmapped; the secondary side fell through to deepseek/swe-bench.
    (re.compile(r"\b(?:BFCL|FCL)(?:\s+v\d+)?\b",             re.I), "bfcl",        "BFCL"),
    # v1.8.10 (RC10, run-25 gap 4): AA-LCR and KingBench join the map
    # the same way HLE did \u2014 names that appear in the corpus with
    # scores attached. AIME takes the optional two-digit edition
    # suffix ("AIME25"), keyed as plain "aime" so editions align.
    (re.compile(r"\bAA-LCR\b",                               re.I), "aa-lcr",      "AA-LCR"),
    (re.compile(r"\bKingBench(?:\s+\d+)?\b",                  re.I), "kingbench",   "KingBench"),
    (re.compile(r"\bGSM8K\b",                                re.I), "gsm8k",       "GSM8K"),
    (re.compile(r"\bMATH(?:[-\s]?500)?\b",                   re.I), "math",        "MATH"),
    (re.compile(r"\bARC[-\s]?AGI\b",                         re.I), "arc-agi",     "ARC-AGI"),
    (re.compile(r"\bHumanity'?s\s+Last\s+Exam\b",             re.I), "hle",         "Humanity's Last Exam"),
    # v1.8.5 (Nov 6): the abbreviation HLE is the same benchmark — it
    # also makes "HLE-Diamond 28.7%" visible, where the full name never
    # appears. Terminal-Bench, PostTrainBench and the other table rows
    # stay unmapped and invisible (documented limit).
    (re.compile(r"\bHLE\b",                                  re.I), "hle",         "Humanity's Last Exam"),
    (re.compile(r"\bGDPx\b",                                 re.I), "gdpx",        "GDPx"),
    # Initial/jobless claims (keep last to not over-match)
    (re.compile(r"\b(?:initial\s+)?jobless\s+claims?\b|\binitial\s+claims?\b", re.I),
     "jobless-claims", "Jobless Claims"),
    (re.compile(r"\bretail\s+sales?\b",                        re.I), "retail-sales", "Retail Sales"),
]

# Crude benchmarks are related but different contracts — flag, don't call it a conflict
_CRUDE_KEYS = frozenset({"wti-crude", "brent-crude"})

# ── Numeric claim extraction patterns ────────────────────────────────────────

# High-confidence colon-separated data lines:
#   "10-Year Treasury Yield: 4.61%"  or  "WTI Crude: $68.43/bbl"
# The trailing lookahead keeps a shot count out of the value slot:
# "MMLU: 5-shot 93.3" must not mint a claim of value 5 — the 5 is a
# measurement condition, not a result (Arch review 2026-11-05, v1.8.1).
_COLON_RE = re.compile(
    r"([A-Za-z&][^:\n]{2,55}):"          # label (2–55 chars)
    r"\s*"
    r"([+-]?\$?\d[\d,\.]*"               # leading digit (with optional sign/$)
    r"(?:%|bps|(?:\s*/bbl)|(?:\s*/oz)|(?:\s+per\s+(?:barrel|oz(?:ounce)?)))?"
    r"(?:\s*[-–]\s*\d[\d,\.]*(?:%|bps)?)?)"  # optional range "4.25-4.75"
    r"(?!\s*-\s*shot\b)",
    re.I,
)

# Lower-confidence inline patterns: "S&P 500 +0.02%" or "S&P 500 reached 5,894"
# Whole-word guard (v1.8.1, gap 3): the entity alternation is followed by
# (?!\w), so "Downloads"/"downloadable" can never match "Dow", "Goldman"
# can never match "Gold", and "MATHEMATICS" can never match "MATH".
# Number guards (v1.8.1, gap 2): the value must not be embedded in another
# token — (?<![A-Za-z0-9@]) blocks the "3" in "Hy3", the "8" in "FP8",
# the "1" in "Pass@1" — and must not be a shot count — the trailing
# lookahead blocks the "5" in "5-shot" so the regex finds the real score
# ("93.3") instead.
_INLINE_ENTITY_RE = re.compile(
    r"\b(S&P\s*500|Nasdaq(?:\s+Composite)?|Dow(?:\s+Jones)?|DJIA|Russell\s+2000|"
    r"\d{1,2}[-\s]?y(?:ear|r)(?:\s+Treasury)?|"
    r"WTI(?:\s+crude)?|Brent(?:\s+crude)?|Gold|VIX|DXY|"
    r"CPI|PPI|PCE|PMI|GDPx|GDP|"
    r"GPQA(?:\s+Diamond)?|BFCL|FCL|SWE[-\s]?bench(?:\s+Verified)?|HumanEval(?:\+)?|"
    r"MMLU[-\s]?Pro|MMLU|MMMU|AIME(?:\d{2})?|GSM8K|MATH(?:[-\s]?500)?|ARC[-\s]?AGI|Humanity'?s\s+Last\s+Exam|HLE|AA-LCR|KingBench(?:\s+\d+)?|"
    r"(?:initial\s+)?jobless\s+claims?|retail\s+sales?)(?!\w)"
    r"[^.!?\n]{0,70}?"
    r"(?<![A-Za-z0-9@])([+-]?\$?\d[\d,\.]*"
    r"(?:%|\s*bps|\s*/bbl|\s*/oz|\s+per\s+(?:barrel|oz)|\s*,\d{3})*)"
    r"(?!\s*-?\s*shot\b)",
    re.I,
)

# Benchmark-reverse pass: "61.3% on GPQA" — the score precedes the
# benchmark name, so the forward inline pattern cannot see it. Restricted
# to benchmark names + a % value so prose percentages never match.
_BENCHMARK_NAMES_RE = (
    r"GPQA(?:\s+Diamond)?|BFCL|FCL|SWE[-\s]?bench(?:\s+Verified)?|HumanEval(?:\+)?|"
    r"MMLU[-\s]?Pro|MMLU|MMMU|AIME(?:\d{2})?|GSM8K|MATH(?:[-\s]?500)?|ARC[-\s]?AGI|Humanity'?s\s+Last\s+Exam|HLE|AA-LCR|KingBench(?:\s+\d+)?|"
    r"GDPx"
)
_BENCHMARK_REVERSE_RE = re.compile(
    r"(\d+\.?\d*\s*%)[^.!?\n]{0,40}?\b(" + _BENCHMARK_NAMES_RE + r")\b",
    re.I,
)

# Score fractions (v1.8.10, RC10 run-25 gap 5): "33.2/60" — the
# numerator is the score, the denominator is the scale. The fraction
# pass mints the numerator under the benchmark name and records the
# denominator; the denominator itself is never a claim.
_FRACTION_RE = re.compile(r"(\d+\.?\d*)\s*/\s*(\d+\.?\d*)")
_FRACTION_SCORE_VERB_RE = re.compile(
    r"\b(?:scored|scoring|score of|achieved|reached)\b", re.I)

# v1.8.8: benchmark names the CamelCase detector misses — "CVE
# Rediscovery" is all-caps + one hump, "Terminal-Bench-Science" is
# hyphenated, "Humanity's Last Exam" is title-case words. A phrase
# match here is what lets a prose percentage ("identified 89.6% of
# vulnerabilities in its internal CVE Rediscovery evaluation") read
# as a score on that benchmark instead of a count of the noun after
# the number. Only names that actually appear in the corpus with
# scores attached; list items with no scores (OSWorld, FrontierSWE)
# stay out.
_GENERIC_BENCHMARK_PHRASES = (
    "CVE Rediscovery",
    "Terminal-Bench-Science",
    # v1.8.9: the spaced form — the primary writes "Terminal-Bench
    # Science (70.5%)", not the all-hyphen form, so the paren rule
    # needs this spelling too.
    "Terminal-Bench Science",
    "Chartography",
    "Humanity's Last Exam",
    # v1.8.8 r2 (run-17 gap 4): hyphenated / all-caps / multi-word
    # benchmark and index names the CamelCase detector misses —
    # "Terminal-Bench" (pipe-row scores never keyed), "DeepSWE",
    # "OSWorld", "Last Secure Code Bench" (22%→31.8% across three
    # docs), "Artificial Analysis" (the AA Index).
    "Terminal-Bench",
    "DeepSWE",
    "OSWorld",
    "Last Secure Code Bench",
    "Artificial Analysis",
    # v1.8.8 r2 (run-17 gap 3, follow-on): "SWE-bench" — without it
    # a SWE-bench score is bench-less and the merge absorbs it into
    # the nearest benched group by value alone (76.2 landed on
    # DeepSWE 75.7, a false alignment; before that it landed on
    # Terminal-Bench, a false conflict).
    "SWE-bench",
    # "RoboDojo Sim" is half-detected ("RoboDojo" is CamelCase) — the
    # phrase is the fuller name the primary's row uses, so a medium
    # "RoboDojo Sim: Astra 29.8%" keys onto it instead of a bare
    # "RoboDojo" group that can never merge.
    "RoboDojo Sim",
    # v1.8.9 (run-20 gap 4): "SWE-sweep" — the harness-sensitive
    # benchmark whose 39.0% (Antigravity) vs 12.8% (shared mini-SWE
    # harness) pair never aligned because the name is invisible to
    # the CamelCase detector (all-caps + hyphen).
    "SWE-sweep",
    # v1.8.9 (run-20 gap 10): "Agent Arena" — the Arena board score
    # ("debuts #2 globally with a score of 1336 on Arena's new Agent
    # Arena Index") is bench-less without it and pools with any other
    # bench-less score in the doc.
    "Agent Arena",
    # v1.8.9 (run-20 gap 14): "Vals Index" — the Vals ranked scores
    # ("Neon Extra High second at 70.87% on Vals Index v2.2") never
    # key without it, so Neon's 70.87 never mints at all (no metric
    # cue in its clause) while Fable/Sonnet/Astra mint bench-less —
    # and the stated ±0.94pp uncertainty has no benchmark group to
    # attach to for the separability check.
    "Vals Index",
    # v1.8.9 (run-20 gap 12): "Agents' Last Exam" — the Kingy
    # comparison rows ("Agents' Last Exam v1.1: 75.8% vs 71.6% vs
    # 73.0%.") never key without it, so the 75.8% minted as a bare
    # "agents" figure and pooled with the 99.2% pass rate.
    "Agents' Last Exam",
    # v1.8.9 (run-20 gap 14): "Coding Agent Index" — Artificial
    # Analysis runs TWO indexes (Intelligence Index and Coding Agent
    # Index) and the org name alone cannot tell them apart. Without
    # the index name, a sentence naming "Artificial Analysis's
    # separate Coding Agent Index" reads as naming exactly one
    # benchmark (the org), and the next sentence's scores inherit the
    # Intelligence Index — a false conflict (Fable 58 vs 65).
    "Coding Agent Index",
    # RC11 (run-28/29/30 gaps): BFCL/FCL (the function-calling
    # benchmark), Decision Index (Liquid's index — the org name
    # "Artificial Analysis" is not the index), IFBench, tau2-Bench
    # and tau3-Bench (lowercase-led, invisible to CamelCase),
    # POLLUX, HLE-with-tools (hyphenated benchmark name), AA-LCR
    # (a mapped benchmark the generic resolver is blind to — its
    # all-caps hyphenated name matches neither CamelCase nor the
    # phrase list, so "70.33 on AA-LCR" benched to GraphWalks).
    "BFCL",
    "FCL",
    "Decision Index",
    "IFBench",
    "tau2-Bench",
    "tau3-Bench",
    "POLLUX",
    "HLE-with-tools",
    "AA-LCR",
    # Gaps build 2026-12-08 (run-39 gap 11): the ASR benchmarks.
    # Without them the Arabic 19.96% and the CHiME-6 13.26% both mint
    # as bench-less "score" and pool into one needs-source-
    # clarification group (spread 6.7) — the same false pooling the
    # run-17 SWE-bench entry was added to stop. FLEURS keys the
    # 2.99% average (which the new WER cue now mints) and the 0.3pp
    # gap's context.
    "CHiME-6",
    "Open Universal Arabic ASR Leaderboard",
    "FLEURS",
)
_GENERIC_BENCHMARK_PHRASE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in _GENERIC_BENCHMARK_PHRASES) + r")\b",
    re.I,
)


def _generic_benchmark_phrase(text: str) -> str:
    """The benchmark phrase in text, if any, from the phrase list
    (_generic_benchmark misses these: CVE Rediscovery, hyphenated
    and title-case names). Returns the canonical phrase as listed,
    or "" when none matches.
    RC11 (run-28 gap 2): "FCL" is the same benchmark as "BFCL"
    (the Berkeley Function Calling Leaderboard's short name), so it
    canonicalizes to "BFCL" — otherwise the primary's FCL scores
    and the secondaries' BFCL scores key under different slugs and
    never meet."""
    m = _GENERIC_BENCHMARK_PHRASE_RE.search(text)
    if not m:
        return ""
    hit = m.group(0)
    for p in _GENERIC_BENCHMARK_PHRASES:
        if p.lower() == hit.lower():
            return "BFCL" if p == "FCL" else p
    return hit


def _span_bench_slugs(span: str) -> set:
    """Benchmark slugs named in a claim's sentence span (phrase list
    + CamelCase tokens, stoplist excluded). Used by the merge's
    bench-attach guard: a bench-less score whose sentence names
    benchmarks must not attach to one it never names."""
    slugs = set()
    for p in _GENERIC_BENCHMARK_PHRASES:
        if re.search(r"\b" + re.escape(p) + r"\b", span, re.I):
            # RC11: "FCL" canonicalizes to the "bfcl" slug (see
            # _generic_benchmark_phrase) so the guard agrees with
            # the key.
            slugs.add("bfcl" if p == "FCL" else
                      re.sub(r"[^a-z0-9]+", "-", p.lower()).strip("-"))
    for m in _GENERIC_CAMEL_RE.finditer(span):
        if m.group(0).lower() not in _GENERIC_BENCH_ORG_STOPLIST:
            slugs.add(re.sub(r"[^a-z0-9]+", "-", m.group(0).lower()).strip("-"))
    return slugs

# ── Benchmark table rows (v1.8.7, Arch gate point 1) ─────────────────────
# A list-item row names a benchmark and then a run of model scores:
#   "- FrontierCode 2.0 agentic coding: Fable 5.2 49.1% (Xhigh), Fable 5.1 32.4%, ..."
#   "- Humanity's Last Exam (with tools): Fable 5.2 74.2%, Fable 5.1 65.6%, ..."
# The mapped passes cannot read these rows: the inline pass meets the
# model's VERSION number first ("Fable 5.2") and stops, and the
# unmapped benchmarks (FrontierCode, CVE Rediscovery, OSWorld) are not
# in the entity map at all. A row is parsed structurally: the label
# before the first colon names the benchmark; each "Model Version %"
# pair after it is that model's score on that benchmark. The model is
# part of the claim's identity — one doc's row is a value set with
# different qualified identities, never a self-conflict.
_TABLE_ROW_RE = re.compile(r"^\s*[-•*]\s+(.+)$", re.M)
_TABLE_VERSION_RE = re.compile(r"\bv?\d+(?:\.\d+){1,2}\b|\bv\d+\b", re.I)


def _table_benchmark_name(label: str) -> str:
    """The benchmark name in a table-row label, versions and descriptors
    stripped: "FrontierCode 2.0 agentic coding" -> "FrontierCode",
    "CVE Rediscovery" -> "CVE Rediscovery", "Terminal-Bench-Science
    0.1" -> "Terminal-Bench-Science". Leading capitalized words only;
    a lowercase descriptor ("agentic", "business") ends the name."""
    clean = re.sub(r"\([^)]*\)", "", label)
    clean = _TABLE_VERSION_RE.sub("", clean)
    words = clean.split()
    name: List[str] = []
    for w in words:
        w = w.strip(",;")
        if not w:
            continue
        if w[0].isupper() or "-" in w:
            name.append(w)
        else:
            break
        if len(name) >= 3:
            break
    return " ".join(name)


def _parse_table_rows(text: str) -> List[Dict]:
    """Parse benchmark table rows into (benchmark, model, score) entries.

    Each entry: {"benchmark_key" (mapped key or ""), "benchmark_name",
    "model_slug", "model_display", "value" (float), "raw" ("% string"),
    "version" (mapped-benchmark version from the label, else ""),
    "variant" (mapped-benchmark variant from the label, else ""),
    "line" (the row text)}. Rows without a colon separator or without
    any model-score pair are not table rows and yield nothing."""
    entries: List[Dict] = []
    for line_m in _TABLE_ROW_RE.finditer(text):
        line = line_m.group(1).strip()
        if ":" not in line:
            continue
        label, rest = line.split(":", 1)
        label = label.strip()
        if not label:
            continue
        mapped = _normalize_entity_key(label)
        key = mapped[0] if mapped else ""
        name = _table_benchmark_name(label)
        if not key and not name:
            continue
        version = _benchmark_version(key, label) if key else ""
        variant = _benchmark_variant(key, label) if key else ""
        # v1.8.7: pairs belong to the row's first clause only. A
        # summary line ("- AA-Briefcase v1.1: all five columns match.
        # Remote Labor Index: ... RoboDojo Sim: Astra 29.8% ...")
        # is not a table row — the 29.8% is a RoboDojo score, not an
        # AA-Briefcase one, and the row parser must not reach past
        # the first sentence boundary to claim it.
        rest = re.split(r"(?<=[.!?])\s+", rest, maxsplit=1)[0]
        for pm in _TABLE_PAIR_RE.finditer(rest):
            model_display = pm.group(1).strip()
            raw = pm.group(2).strip()
            try:
                value = float(raw.rstrip("%").strip())
            except ValueError:
                continue
            entries.append({
                "benchmark_key":  key,
                "benchmark_name": name,
                "model_slug":     _model_slug(model_display),
                "model_display":  model_display,
                "value":          value,
                "raw":            raw,
                "version":        version,
                "variant":        variant,
                "line":           line,
            })
        # v1.8.8 r2: a row with a single bare number after the colon
        # and no model-score pair ("- DeepSWE v1.1 (agentic coding):
        # 75.7", "- CodeArena, Elo (web development): 1750") still
        # states a score — the bare number IS the row's value, subject
        # unstated. Only for unmapped benchmarks: a mapped row's bare
        # number already has the mapped pass's colon handling, and the
        # generic table-row pass below only covers the unmapped ones.
        # A rest with two numbers ("22 to 31.8") is a range, not a
        # single value, and yields nothing here.
        if not key:
            bare = re.search(r"^\s*(\d+\.?\d*)\s*$", rest.strip())
            if bare:
                entries.append({
                    "benchmark_key":  "",
                    "benchmark_name": name,
                    "model_slug":     "",
                    "model_display":  "",
                    "value":          float(bare.group(1)),
                    "raw":            bare.group(1),
                    "version":        version,
                    "variant":        variant,
                    "line":           line,
                })
    # v1.8.10b (RC10b, run-26 gap 5): pipe-delimited markdown tables.
    # A plain pipe table — header row naming the models, data rows
    # naming the benchmark in the first cell — is the same shape as
    # the colon rows above, with columns instead of pairs. The
    # CellCog table ("Benchmark | SWE-2.1 | ... | Claude Opus 5.5" /
    # "Terminal-Bench 4.1 | 50.0 | ... | 65.8") was invisible to the
    # Sieve: 0.129 extraction on that feed, and Terminal-Bench 24.2,
    # FrontierCode 41.3, ProgramBench 44.0/17.0, SWE-Atlas 71.0, SWE
    # Marathon 54.9 never aligned. One entry per cell; the model is
    # the header cell's slug (via _model_slug, so "Claude Opus 5.5"
    # is opus-5-5 and "Muse Wonder" is muse-wonder), the benchmark
    # is the row label via _table_benchmark_name. A header's first
    # cell must be a table label (benchmark/metric/test/eval, or
    # empty) and at least two of its remaining cells model-like, and
    # a data row must sit within 10 lines below a header, have the
    # same cell count, resolve its first cell to a benchmark name,
    # and have all-numeric remaining cells — so a prose line with
    # pipes never parses as a table. A separator row (|---|---|) is
    # skipped, not parsed.
    _pipe_headers: List[Tuple[int, List[str]]] = []
    for _li, _raw in enumerate(text.split("\n")):
        if "|" not in _raw:
            continue
        _cells = [c.strip() for c in _raw.strip().strip("|").split("|")]
        if len(_cells) < 3:
            continue
        if all(re.fullmatch(r"[:\- ]+", c or " ") for c in _cells):
            continue
        _first = _cells[0].lower()
        if _first in ("benchmark", "metric", "test", "eval", "evaluation", ""):
            _modelish = 0
            for _h in _cells[1:]:
                if _MODEL_TOKEN_RE.search(_h) or re.search(r"\d", _h) \
                        or re.fullmatch(r"(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)+", _h):
                    _modelish += 1
            if _modelish >= 2:
                _pipe_headers.append((_li, _cells))
            continue
        for _hli, _hCells in reversed(_pipe_headers):
            if _li - _hli > 10 or _li - _hli < 1:
                continue
            if len(_cells) != len(_hCells):
                continue
            _label = _cells[0]
            _name = _table_benchmark_name(_label)
            if not _name:
                continue
            _mapped = _normalize_entity_key(_label)
            _key = _mapped[0] if _mapped else ""
            _version = _benchmark_version(_key, _label) if _key else ""
            _variant = _benchmark_variant(_key, _label) if _key else ""
            _vals: List[str] = []
            _ok = True
            for _c in _cells[1:]:
                _m = re.fullmatch(r"(\d[\d,]*\.?\d*)\s*%?", _c)
                if not _m:
                    _ok = False
                    break
                _vals.append(_m.group(1))
            if not _ok:
                continue
            for _hCell, _rawv in zip(_hCells[1:], _vals):
                try:
                    _v = float(_rawv.replace(",", ""))
                except ValueError:
                    continue
                entries.append({
                    "benchmark_key":  _key,
                    "benchmark_name": _name,
                    "model_slug":     _model_slug(_hCell),
                    "model_display":  _hCell,
                    "value":          _v,
                    "raw":            _rawv,
                    "version":        _version,
                    "variant":        _variant,
                    "line":           _raw.strip(),
                })
            break
    # v1.8.9 (run-20 gap 6): "vs" comparison rows — a bare line
    # "Benchmark: v1% vs v2% vs v3%." whose model order comes from a
    # preceding "(Model vs Model vs Model)" header ("Selected
    # November results published by DeepMind (Neon vs Opus 5.5 vs
    # GPT-6.2 Sol):"). The values are the models' scores in header
    # order; without a header the row is unparseable (no model per
    # value) and stays a sentence-loop claim. "(unreported)" values
    # are skipped. Percentage rows only: the generic row pass
    # upgrades these as percentage/score claims, and a bare-number
    # row (AA Index "61 vs 59 vs 57") already aligns through the
    # sentence loop — rewriting its role would split it. Only a
    # label that resolves to a benchmark (mapped key, phrase list,
    # CamelCase, hyphenated) counts — a prose line with the same
    # shape never does. The header must sit within 15 lines above
    # the row, so a stale header cannot claim a later table.
    _VS_ROW_RE = re.compile(
        r"^(.+?):\s*(\d[\d,]*\.?\d*\s*%|\(unreported\))\s+vs\.?\s+"
        r"(\d[\d,]*\.?\d*\s*%|\(unreported\))\s+vs\.?\s+"
        r"(\d[\d,]*\.?\d*\s*%|\(unreported\))\.?\s*$", re.I)
    lines = text.split("\n")
    header_models: List[str] = []
    header_idx = -100
    for li, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        hm = re.search(r"\(([^)]+)\)", stripped)
        if hm:
            parts = [p.strip() for p in
                     re.split(r"\s+vs\.?\s+", hm.group(1), flags=re.I)]
            if len(parts) >= 2 and all(
                    _MODEL_TOKEN_RE.fullmatch(p) for p in parts):
                header_models = parts
                header_idx = li
                continue
        m = _VS_ROW_RE.match(stripped)
        if not m or not header_models or li - header_idx > 15:
            continue
        label = m.group(1).strip()
        values = [m.group(2), m.group(3), m.group(4)]
        if len(values) != len(header_models):
            continue
        mapped = _normalize_entity_key(label)
        key = mapped[0] if mapped else ""
        name = _table_benchmark_name(label)
        if not key and not name:
            continue
        if not key and not _generic_benchmark_phrase(label) \
                and not _GENERIC_CAMEL_RE.search(name) \
                and "-" not in name:
            continue
        version = _benchmark_version(key, label) if key else ""
        variant = _benchmark_variant(key, label) if key else ""
        for model_display, raw in zip(header_models, values):
            if raw is None or "unreported" in raw.lower():
                continue
            try:
                value = float(raw.rstrip("%").replace(",", "").strip())
            except ValueError:
                continue
            entries.append({
                "benchmark_key":  key,
                "benchmark_name": name,
                "model_slug":     _model_slug(model_display),
                "model_display":  model_display,
                "value":          value,
                "raw":            raw.strip(),
                "version":        version,
                "variant":        variant,
                "line":           stripped,
            })
    # Grid pass (RC11 contract fix, R28-07): a "Columns: A, B, ..."
    # header names the columns of the grid rows that follow —
    # "Label: v1, v2, ..." — so every cell mints with its column
    # model's identity, through the mapped pass and the generic
    # table-row pass below. "no score" and "X / Y" cells mint
    # nothing, and a cell that is not a single number is skipped
    # (never guessed). A row whose cell count differs from the
    # header's is skipped whole. The header expires after 60 lines
    # or at a heading; "Same column order." re-activates it for
    # the next table. A "Columns:" line is a header line, never a
    # data row.
    _grid_cols: List[str] = []
    _grid_seen = -100
    for _gi, _gline in enumerate(lines):
        _gstrip = _gline.strip()
        _hm = re.search(r"\bColumns?\s*:\s*(.+)$", _gstrip)
        if _hm:
            _parts = [p.strip(" .") for p in _hm.group(1).split(",")]
            if len(_parts) >= 2:
                _grid_cols = _parts
                _grid_seen = _gi
            continue
        if not _grid_cols:
            continue
        if _gi - _grid_seen > 60 or _gstrip.startswith("#"):
            _grid_cols = []
            continue
        if re.search(r"same column order", _gstrip, re.I):
            _grid_seen = _gi
            continue
        _rm = re.match(r"^\s*[-*]?\s*([A-Za-z][^:\n]{1,80}?):\s+(.+)$", _gline)
        if not _rm:
            continue
        _glabel = _rm.group(1).strip()
        _cells = [c.strip() for c in _rm.group(2).split(",")]
        if len(_cells) != len(_grid_cols):
            continue
        _gmapped = _normalize_entity_key(_glabel)
        _gkey = _gmapped[0] if _gmapped else ""
        _gname = _table_benchmark_name(_glabel)
        if not _gkey and not _gname:
            continue
        _gversion = _benchmark_version(_gkey, _glabel) if _gkey else ""
        _gvariant = _benchmark_variant(_gkey, _glabel) if _gkey else ""
        for _gdisplay, _gcell in zip(_grid_cols, _cells):
            _gcell = _gcell.rstrip(".")
            if not _gcell or _gcell.lower() == "no score":
                continue
            if "/" in _gcell:
                continue
            if not re.fullmatch(r"\d[\d,]*\.?\d*\s*%?", _gcell):
                continue
            try:
                _gval = float(_gcell.rstrip("%").replace(",", "").strip())
            except ValueError:
                continue
            entries.append({
                "benchmark_key":  _gkey,
                "benchmark_name": _gname,
                "model_slug":     _model_slug(_gdisplay),
                "model_display":  _gdisplay,
                "value":          _gval,
                "raw":            _gcell,
                "version":        _gversion,
                "variant":        _gvariant,
                "line":           _gstrip,
            })
    return entries


# Pricing-row pass (Sieve gap 2026-11-01: a $15/$75 pricing row vs no row
# was invisible because pricing was not an entity). A $ amount counts as
# a pricing claim only when pricing words sit nearby, so market prices
# ("WTI Crude: $68.43/bbl") never match. Input/output words split the
# key so an input price and an output price are never conflated.
_PRICING_WORDS_RE = re.compile(
    r"\b(pric(?:e|ing)|per\s+(?:million|1M)\s+tokens?|per\s+(?:million|1M)\b|"
    r"tokens?|per[-\s]?task|cache[sd]?|batch|fast)\b", re.I)
_INPUT_WORD_RE = re.compile(r"\binput\b", re.I)
_OUTPUT_WORD_RE = re.compile(r"\boutput\b", re.I)
# v1.8.5 (Nov 6): "cached" and "per task" are their own pricing tiers —
# $0.03 cached input is not an input price and $1.18/task is not an
# output price, and "per task" must also count as a pricing word so a
# per-task price mints at all. The per-task regex requires "per" so
# "per index task" (a token count, not a price) never matches.
_CACHED_WORD_RE = re.compile(r"\bcached\b", re.I)
_PER_TASK_RE = re.compile(r"\bper[-\s]?task\b|\b/task\b", re.I)
# v1.8.7 (Arch gate point 1): fast-mode and batch prices are their own
# tiers too — "$16 per million input tokens" in a fast-mode sentence
# is a fast-input price, not the standard input price, and "$4 / $20
# batch" is a batch price. "cache" (not only "cached") names the
# cached tier ("cache reads ($0.20 against $0.25)"), and "per index
# task" IS a per-task price ("61.82 for $9.08 per index task").
_BATCH_WORD_RE = re.compile(r"\bbatch\b", re.I)
_FAST_WORD_RE = re.compile(r"\bfast\b", re.I)
_CACHE_WORD_RE = re.compile(r"\bcache\b", re.I)
# RC11 (run-29 gap A4): a per-task price may be quoted per million
# tasks ("$133 per million tasks", "$133 cost per 1M tasks") or in
# the plural ("per tasks") — the old pattern only matched "per
# task" / "per index task" / "/task", so those prices minted as bare
# pricing and abstained (10 unmatched_claims in run 29).
_PER_TASK_RE = re.compile(r"\bper[-\s]?(?:(?:million|1M)\s+)?(?:index\s+)?tasks?\b|\b/tasks?\b", re.I)
# A "$A (and|/) $B ... input and output" construction assigns tiers
# POSITIONALLY: the first amount is the first tier word's price, the
# second amount the second's ("$8 and $40 per million input and
# output tokens" — $8 is input, $40 is output; the nearest-word rule
# keyed both as input). The tier words may come in either order.
_PRICING_PAIR_RE = re.compile(
    r"\$\s?(\d[\d,\.]*)\s*(?:and|/)\s*\$\s?(\d[\d,\.]*)"
    r"[^.!?\n]{0,60}?\b(input|output)\b\s*(?:and|/)\s*\b(output|input)\b",
    re.I,
)
# Price-era cues (v1.8.7, Arch gate point 2): a price is the PRIOR
# price when it is introduced as superseded ("down from $10 and
# $50"), or when it is on the second side of an "against/vs" pair in
# a sentence naming a prior model/version ("against $10 / $50 for
# Claude Fable 5.1", "cache reads ($0.20 against $0.25)" in a
# "cheaper than Fable 5.1" sentence). A current price and a prior
# price for the same tier are an expected contrast, never a conflict.
_PRIOR_CUE_RE = re.compile(
    r"\b(down from|previously|before|earlier|prior|old)\b",
    re.I,
)
_PRIOR_MODEL_RE = re.compile(
    r"\b(?:5\.1|previous|older|earlier|for\s+(?:claude\s+)?"
    r"(?:fable|mythos|opus|sonnet|gemini)\s+5\.1)\b",
    re.I,
)
_FAST_MODE_RE = re.compile(r"\bfast[-\s]?mode\b", re.I)


# A tier word that describes SPEED, not a price tier, must never
# resolve a tier: "Up to 2.5x higher output tokens per second" names
# the fast mode's output SPEED; the $16 / $80 after it are the fast
# INPUT and OUTPUT prices, not two output prices. A tier word
# followed by "tokens per second" is a speed descriptor.
_SPEED_DESCRIPTOR_RE = re.compile(r"^\s+tokens?\s+per\s+second\b", re.I)
_PAIR_AMOUNTS_RE = re.compile(r"\$\s?(\d[\d,\.]*)\s*(and|/)\s*\$\s?(\d[\d,\.]*)")


def _tier_word_is_speed(text: str, word_end: int) -> bool:
    """True when a tier word is followed by 'tokens per second' — a
    speed descriptor, not a price tier."""
    return bool(_SPEED_DESCRIPTOR_RE.match(text[word_end:word_end + 25]))


def _tier_word_trails_amount(text_before: str) -> bool:
    """True when the text immediately before a tier word ends with a
    $ amount ("$0.2 cached" — the 'cached' trails the $0.2 price and
    belongs to it, not to the next price). v1.8.8 r2: the backward
    and clause-level tier branches used to steal a previous price's
    trailing qualifier ("[$4 in · $0.2 cached · $20 out / 1M]" gave
    $20 the cached tier) — a tier word that directly trails a $
    amount is that amount's qualifier, never the next amount's."""
    return bool(re.search(r"\$\s*[\d,]+(?:\.\d+)?\s*$", text_before))


_DOT_LIST_TIER_WORDS = {
    "in": "input", "out": "output", "cached": "cached",
    "cache": "cached", "batch": "batch",
}


def _dot_list_tier(text: str, amount_start: int) -> str:
    """Tier from a "·"-separated price list: "[$4 in · $0.2 cached ·
    $20 out / 1M]" — each amount takes the tier word in its own
    segment, after the amount. "in"/"out" are abbreviations the
    full-word tier regexes never see, and the "·" separators mean the
    pair rule ("and"/"/" between amounts) never fires either. Only
    fires on a line with "·" and at least two $ amounts, so a lone
    "$4 in tokens" never reads "in" as input. Returns "" when the
    amount sits in no such list or its segment names no tier."""
    line_start = text.rfind("\n", 0, amount_start) + 1
    nl = text.find("\n", amount_start)
    line = text[line_start:nl if nl != -1 else len(text)]
    if "·" not in line or line.count("$") < 2:
        return ""
    amt_off = amount_start - line_start
    pos = 0
    for part in line.split("·"):
        seg_start = pos
        seg_end = pos + len(part)
        pos = seg_end + 1  # skip the "·"
        if not (seg_start <= amt_off < seg_end):
            continue
        after = part[amt_off - seg_start:]
        m = re.search(r"\b(in|out|cached|cache|batch)\b", after, re.I)
        if m:
            return _DOT_LIST_TIER_WORDS[m.group(1).lower()]
        return ""
    return ""


def _pricing_pair_tiers(text: str) -> Dict[int, str]:
    """Positional tier assignment for "$A (and|/) $B ... input and
    output" constructions: {amount_digit_start: tier}. The first
    amount takes the first tier word, the second amount the second.

    Mirror pairs: a "$A and $B" pair with no tier words after it
    takes the tier order of the sentence's earlier prices ("$8 and
    $40 per million input and output tokens, down from $10 and $50"
    — $10 is input, $50 is output, the same order as the sentence's
    earlier pair; "down from $10 and $50, respectively" likewise).
    When the most recent tier word before the pair is a tier FAMILY
    (batch, cached), the pair takes that family's input/output
    ("batch ($4 / $20 against $5 / $25)" — $5 is batch-input, $25
    batch-output). A slash pair ("$A / $B") with no tier words
    anywhere before it in the sentence defaults to input-then-output
    — API pricing pairs are listed input first; an "and" pair with
    no tier words stays unassigned (fail-closed: "$10 and $50 on
    standard tasks" for a different model must not become an
    input/output claim)."""
    out: Dict[int, str] = {}
    # Direct pairs: "$A and $B ... input and output".
    for m in _PRICING_PAIR_RE.finditer(text):
        out[m.start(1)] = m.group(3).lower()
        out[m.start(2)] = m.group(4).lower()
    # Mirror / default pairs.
    for m in _PAIR_AMOUNTS_RE.finditer(text):
        # Group 1 is the first amount, group 2 the separator ("and" /
        # "/"), group 3 the second amount.
        if m.start(1) in out or m.start(3) in out:
            continue
        # The sentence fragment before the pair (after the last
        # sentence break).
        before = text[max(0, m.start() - 200):m.start()]
        cut = -1
        for sep in ("\n", ". "):
            p = before.rfind(sep)
            if p != -1:
                cut = max(cut, p + len(sep))
        if cut != -1:
            before = before[cut:]
        # Tier words before the pair, in order (speed descriptors
        # excluded — "output tokens per second" is not a tier).
        tiers: List[str] = []
        for wm in re.finditer(r"\b(input|output|cached|cache|batch)\b", before, re.I):
            if _tier_word_is_speed(before, wm.end()):
                continue
            tiers.append(wm.group(1).lower())
        if tiers:
            last = tiers[-1]
            if last in ("cached", "cache"):
                out[m.start(1)] = "cached"
                out[m.start(3)] = "cached"
                continue
            if last == "batch":
                out[m.start(1)] = "batch-input"
                out[m.start(3)] = "batch-output"
                continue
            if len(tiers) >= 2:
                first, second = tiers[0], tiers[1]
                if first != second and first in ("input", "output") \
                        and second in ("input", "output"):
                    out[m.start(1)] = first
                    out[m.start(3)] = second
                    continue
        # Slash pairs with no tier words before them default to
        # input-then-output (API pricing convention). "And" pairs do
        # not default — they stay unassigned.
        if m.group(2) == "/":
            out[m.start(1)] = "input"
            out[m.start(3)] = "output"
    # Worker B (v1.8.9 correction, Nov 10 unmatched): "against" pairs.
    # "$A against $B <tier-word>" — the tier word immediately after
    # the second amount names BOTH amounts' tier ("$6.721 against
    # $12.82 per task" — both are per-task prices; the first amount
    # carries no tier word of its own and used to mint as bare
    # pricing, i.e. an unmatched claim). The tier word must follow
    # the second amount directly (an optional "per million" may
    # intervene); a tier word in a later clause never counts
    # ("$0.20 against $0.25) and batch ..." — the $0.25 is cached,
    # not batch, so the lookahead stops at the closing paren).
    for m in re.finditer(
            r"\$\s?(\d[\d,\.]*)\s+against\s+\$\s?(\d[\d,\.]*)", text, re.I):
        if m.start(1) in out or m.start(2) in out:
            continue
        after = text[m.end():m.end() + 30]
        tm = re.match(
            r"\s*(?:per\s+(?:million|1M)\s+)?"
            r"(input|output|cached|cache|batch|per[-\s]?task)\b",
            after, re.I)
        if not tm:
            continue
        tier = tm.group(1).lower().replace(" ", "-")
        if tier == "cache":
            tier = "cached"
        out[m.start(1)] = tier
        out[m.start(2)] = tier
    return out


_FUTURE_MONTH_RE = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
# A price taking effect at a later date: "starting/from/effective
# <Month> <day>" ("$4 starting December 1", "$4 / $20 from Dec. 1"),
# or "takes effect (on) <Month> <day>" ("the new rate takes effect
# December 1" — run-20 gap 3). The day is optional: the extractor's
# "sentence" is ". "-delimited, so an abbreviated month ("Nov.",
# "Dec.") truncates the sentence at the abbreviation's period and the
# day never reaches the era check ("then $4 / $20 from Dec" — the "1"
# sits in the next fragment).
_FUTURE_EFFECTIVE_RE = re.compile(
    r"\b(?:starting|from|effective|takes?\s+effect(?:\s+on)?)\s+" + _FUTURE_MONTH_RE + r"\.?(?:\s+\d{1,2})?",
    re.I,
)
# A price that runs through a stated end date ("rates run through
# November 30", "the $2 rate holds through Nov. 30") is the price in
# effect now, ending on that date — current, not future. The verb
# must be a continuation verb: a change verb ("rise to") in the same
# clause means the price AFTER the date, which the future rule owns.
_THROUGH_CURRENT_RE = re.compile(
    r"\b(?:runs?|lasts?|holds?|remains?|stays?|valid|good|applies|apply)\b[^.!?\n]{0,60}?\bthrough\s+"
    + _FUTURE_MONTH_RE + r"\.?(?:\s+\d{1,2})?",
    re.I,
)
# A sentence that opens with a date and then changes a price
# ("December 1, 2026: the API price becomes $4 ...") — the date is
# the new price's effective date, not the old one's. An optional list
# marker ("- December 1, 2026: ...") does not change that.
_FUTURE_LEADING_DATE_RE = re.compile(
    r"^\s*(?:[-•*]\s*)?" + _FUTURE_MONTH_RE + r"\.?\s+\d{1,2},?\s+\d{4}\s*:",
    re.I,
)
_FUTURE_CHANGE_VERB_RE = re.compile(
    r"\b(?:becomes?|changes?\s+to|(?:rises?|increases?|drops?|falls?|moves?|switch(?:es)?)\s+to)\b",
    re.I,
)


# An explicit current-era marker: the price is stated as the price in
# effect now ("costs $2 today", "now costs $2", "currently $2",
# "the new price is $2", "$2 at present"). The set mirrors the
# prior-cue reset markers the era check already treated as current
# ("now"/"currently"/"new"), plus "today" and "at present". A price
# with no era marker at all is era "unknown", never "current" — an
# unstated effective date must fail closed (Arch audit 2026-11-13:
# an undated "$4 per million tokens" must not contradict a dated
# "$2 today", and must not silently align with it either).
_CURRENT_MARKER_RE = re.compile(
    r"\b(?:today|now|currently|new|at\s+present)\b",
    re.I,
)


def _pricing_era(sentence: str, amount_start: int) -> str:
    """Price era for one $ amount: "future" when the amount is a price
    taking effect at a later date, "prior" when the amount is
    introduced as superseded ("down from $10") or sits on the second
    side of an "against"/"vs" pair in a sentence naming a prior
    model/version, "current" ONLY when the sentence states the price
    is in effect now (an explicit current marker before the amount,
    or just after it — "costs $2 today"), and "unknown" otherwise.
    "Unknown" is the fail-closed default: a price that states no era
    never stands in for a stated one, so it partitions apart from
    both "current" and "future" prices instead of contradicting or
    silently aligning with them. Two unstated prices still compare
    with each other (unknown == unknown) — that is the November 11
    replay's behaviour, where all four $2/$10 reports state no era
    and align. A prior cue applies to the whole price list in its
    sentence ("Previously $10 input and $50 output" — the $50 is
    prior too, not just the $10), unless a current marker resets it
    after the cue. Future is checked first: a sequenced change
    ("through November 30, then $4 starting December 1") names the
    new price, not a superseded one, even when the sentence also
    carries a prior cue elsewhere.
    The future cases, all relative to the amount's position:
    (a) after "then" in a sentence that also names a future-effective
    date ("then $4 and $20 starting December 1"); (b) immediately
    followed by "starting/from/effective <Month>" before the next $
    ("$4.00 starting December 1, 2026"), or by "takes effect (on)
    <Month>"; (c) in a sentence that opens with a date and changes
    the price ("December 1, 2026: the API price becomes $4 ...");
    (d) introduced by a change verb ("rise to", "becomes") after a
    dated end in the same sentence ("rates run through November 30,
    after which they rise to $4"). A price whose own clause says it
    runs through a stated end date ("the $2 rate runs through
    November 30") is current — in effect now, ending on that date."""
    before = sentence[:amount_start]
    # (a) Sequenced change: "then" before the amount, and the
    # sentence names the future-effective date the change lands on.
    if re.search(r"\bthen\b", before, re.I) and _FUTURE_EFFECTIVE_RE.search(sentence):
        return "future"
    # (b) Immediately followed by a future-effective date, before the
    # next $ (a later price's date never counts for this one).
    after = sentence[amount_start:amount_start + 30]
    dollar = after.find("$")
    if dollar != -1:
        after = after[:dollar]
    if _FUTURE_EFFECTIVE_RE.search(after):
        return "future"
    # (c) Sentence opens with the effective date and changes the price.
    if _FUTURE_LEADING_DATE_RE.match(sentence) and _FUTURE_CHANGE_VERB_RE.search(before):
        return "future"
    # (d) v1.8.9 (run-20 gap 3): a price introduced by a change verb
    # after a dated end ("promotional rates run through November 30,
    # after which they rise to $4 ...") is the price AFTER that date
    # — future. The date must precede the amount and the change verb
    # must precede it too; a past-tense change ("dropped to $2 after
    # the November sale") never matches the verb regex, so it cannot
    # be misread as a future price.
    if _FUTURE_CHANGE_VERB_RE.search(before) and re.search(
            r"\b(?:through|after|on)\s+" + _FUTURE_MONTH_RE + r"\.?(?:\s+\d{1,2})?",
            before, re.I):
        return "future"
    prior_m = _PRIOR_CUE_RE.search(before)
    if prior_m:
        # A current marker after the prior cue and before the amount
        # resets the era to current.
        if _CURRENT_MARKER_RE.search(before[prior_m.end():]):
            return "current"
        return "prior"
    # Second side of an "against"/"vs" pair, in a sentence naming a
    # prior model/version: "$0.20 against $0.25" in a "cheaper than
    # Fable 5.1" sentence is the 5.1 price, not the 5.2 price.
    if re.search(r"\b(?:against|vs\.?)\b", sentence[:amount_start]) \
            and _PRIOR_MODEL_RE.search(sentence):
        return "prior"
    # Explicit current marker: in the amount's own clause before it
    # ("now costs $2") — clause-scoped, so a marker belonging to an
    # earlier price in the same sentence ("costs $2 today, ... $4 ...")
    # never leaks onto a later price — or just after it in the same
    # clause ("costs $2 today", "costs $2 per million tokens at
    # present"). The clause bound is the scope: a later price in a
    # different clause never lends this one its marker.
    clause_a, clause_b = _generic_clause_span(sentence, amount_start, amount_start)
    if _CURRENT_MARKER_RE.search(sentence[clause_a:amount_start]) \
            or _CURRENT_MARKER_RE.search(sentence[amount_start:clause_b]):
        return "current"
    # v1.8.9 (run-20 gap 3): a price whose own clause says it runs
    # through a stated end date ("the $2 rate runs through November
    # 30") is the price in effect now, ending on that date — current.
    # Clause-scoped: a "through" in an earlier clause belongs to the
    # old rate, not to a later price introduced by a change verb
    # ("... run through November 30, after which they rise to $4" —
    # the $4's clause has no "through", and rule (d) already claimed
    # it as future).
    if _THROUGH_CURRENT_RE.search(sentence[clause_a:clause_b]):
        return "current"
    # No era stated: unknown, never "current". An unstated price must
    # not contradict a stated one, and must not silently align with
    # one either — it partitions apart from both.
    return "unknown"


# Thinking level for a per-task price: "at high/medium/low (thinking)"
# just after the amount, or a parenthesized level just before it.
_EFFORT_AFTER_RE = re.compile(r"\bat\s+(high|medium|low)\b", re.I)
_EFFORT_BEFORE_RE = re.compile(r"\(\s*(high|medium|low)\s*\)", re.I)


def _pricing_effort(sentence: str, amount_start: int) -> str:
    """Thinking level for one per-task $ amount: high/medium/low.
    After-match first ("$7.76 per task on Carbon at high thinking",
    "$6.59 at medium") — the level named just after the amount,
    within 40 chars and before the next $ (a later price's level
    never counts). Else a parenthesized level just before it in the
    same sentence ("60.0 (high), second, $7.76 per task"). "" when
    the sentence names no level — the price is then level-less and
    partitions with the other level-less per-task prices of its
    subject. Only used for per-task partitioning: a standard-tier
    price does not vary by thinking level, so it never carries one."""
    after = sentence[amount_start:amount_start + 40]
    dollar = after.find("$")
    if dollar != -1:
        after = after[:dollar]
    m = _EFFORT_AFTER_RE.search(after)
    if m:
        return m.group(1).lower()
    before = sentence[max(0, amount_start - 40):amount_start]
    m = _EFFORT_BEFORE_RE.search(before)
    if m:
        return m.group(1).lower()
    return ""


def _pricing_subject(sentence: str, amount_start: int) -> str:
    """The model a per-task price belongs to: the nearest model token
    in the same clause before the amount ("61.82 for $9.08 per task"
    after "Fable 5.2 (High)" is Fable 5.2's per-task cost), or, when
    none precedes it, the model named just after it ("$10.04 for
    Opus 5.5 (Max)" is Opus 5.5's). "$12.82 per task" with no model
    token either side is subject-less. Only used for per-task
    partitioning — standard tiers are not split by subject."""
    clause_a, clause_b = _generic_clause_span(sentence, amount_start, amount_start)
    before = sentence[clause_a:amount_start]
    # Worker B (v1.8.9 correction): a "for <Model>" naming the price's
    # owner just after the amount ("$10.04 for Opus 5.5 (Max)") is a
    # stronger, more local signal than a model at the clause's start
    # ("Fable 5.2 (High) scores 61.82 for $9.08 ... for $10.04 for
    # Opus 5.5" — the $10.04 is Opus's, not Fable's), so check it
    # first. The window ends at the next "$": a "for <Model>" after
    # another price belongs to that price, not this one ("$9.08 per
    # index task against 59.11 for $10.04 for Opus 5.5" — the Opus
    # mention is past the $10.04, so $9.08 keeps its clause subject).
    after = sentence[amount_start:amount_start + 40]
    dollar = after.find("$")
    window = after if dollar < 0 else after[:dollar]
    m = re.search(r"\bfor\s+(" + _MODEL_TOKEN_RE.pattern + r")", window)
    if m:
        return _model_slug(m.group(1))
    best = ""
    for m in _MODEL_TOKEN_RE.finditer(before):
        best = m.group(1)
    if best:
        return _model_slug(best)
    # RC11 (run-29 gap A4): a price-table row names its model at the
    # row's start, in an earlier comma-segment ("Liquid AI d1.3-ultra,
    # 76.4, US$133 per million tasks") — the clause span above stops
    # at the comma, so the row's model is missed and every row's price
    # pools under subject "" (d1.2-ultra's $133 then merges with
    # d1.3-ultra's). Fall back to the last model token in the sentence
    # before the amount, but only in the span after the previous $
    # (or the sentence start when there is none) — a model that
    # belongs to an earlier price in the same sentence never becomes
    # this price's subject.
    own_dollar = sentence.rfind("$", 0, amount_start)
    if own_dollar == -1:
        return ""
    prev_dollar = sentence.rfind("$", 0, own_dollar)
    window = sentence[prev_dollar + 1:own_dollar] if prev_dollar != -1 else sentence[:own_dollar]
    for m in _MODEL_TOKEN_RE.finditer(window):
        best = m.group(1)
    if best:
        return _model_slug(best)
    return ""



_BASELINE_MARKER_RE = re.compile(
    r"\b(?:than|compared\s+with|compared\s+to|versus|vs\.?|against|much\s+as|same\s+as)\b",
    re.I)


def _model_token_is_baseline(before: str, tok_start: int,
                             after: str = "") -> bool:
    """True when a model token is the object of a comparison phrase
    rather than the measured subject: the nearest comparison marker
    (than / compared with|to / versus / vs / against / much as /
    same as) before the token has nothing but other model tokens,
    "and", and whitespace between it and this token ("faster than
    Claude Fable 5.1 and Claude Mythos 5.1" — both are baselines;
    "twice as much as Opus 5.5" — Opus is the baseline). A comma or
    any other word in between ends the comparison list, so a model
    named in a later clause ("faster than Opus, and Mythos costs
    $8") is NOT a baseline. A number + "for" in between ("compared
    to 94.49% for GPT-5.6") is not a bare model list either — that
    shape is the exactly-one fallback's job, not this helper's.
    Worker B: a possessive right after the token ("compared with
    Argon's 50") makes the model the OWNER of the following figure,
    not a baseline — Argon's 50 is Argon's score, even though the
    comparison is against it. `after` is the text after the token
    up to the number; a leading "'s" vetoes the baseline reading."""
    if after.lstrip().startswith("'s"):
        return False
    markers = list(_BASELINE_MARKER_RE.finditer(before[:tok_start]))
    if not markers:
        return False
    rest = before[markers[-1].end():tok_start]
    while True:
        rest = rest.strip()
        if not rest:
            return True
        if rest.lower().startswith("and"):
            rest = rest[3:]
            continue
        m = _MODEL_TOKEN_RE.match(rest)
        if m:
            rest = rest[m.end():]
            continue
        return False


def _pricing_is_against_second_side(sentence: str, amount_start: int) -> bool:
    """True when a $ amount sits on the second side of an "against" /
    "vs" comparison ("$8 / $40 against $4 / $20", "$0.20 against
    $0.25", "$10 / $50 for Claude Fable 5.1" after "against $10") —
    i.e. an "against"/"vs" precedes it in the sentence AND a $ amount
    precedes that "against". The second side belongs to the compared-
    against model, never to the sentence's subject; the first side
    belongs to the sentence's subject. Worker B (v1.8.9 correction):
    the old code let the nearest-model rule claim second-side prices
    for the first side's model (Medium's prior $10/$50 read as
    Fable 5.2's because "Fable 5.2" precedes them)."""
    before = sentence[:amount_start]
    m = None
    for cand in re.finditer(r"\b(?:against|vs\.?)\b", before, re.I):
        m = cand
    if m is None:
        return False
    if "$" not in before[:m.start()]:
        return False
    # The "against" must belong to THIS amount's pair: between the
    # "against" and the amount there may be only the pair's own
    # figures — a bare number or a "$A / $B" slash list ("$8 / $40
    # against $4 / $20": both $4 and $20 are second side). Any
    # other word in between means the "against" belongs to an
    # earlier pair ("$9.08 per index task against 59.11 for $10.04
    # ... (48.21 for $2.45 ..." — the $2.45 is not the second side
    # of the $9.08 pair, the $10.04 is). amount_start points at
    # the digits, so the amount's own "$" is the last char of
    # `before` — strip it before checking the gap.
    gap = before[m.end():]
    if gap.endswith("$"):
        gap = gap[:-1]
    return (re.fullmatch(r"\s*\$?[\d.,]*\s*(?:/\s*\$?[\d.,]*\s*)*", gap)
            is not None
            and "\n" not in gap and ";" not in gap)


def _pricing_against_subject(sentence: str, amount_start: int) -> str:
    """The model a price belongs to when it is the second side of an
    "against" comparison naming a different model ("Fable 5.2 costs
    twice as much as Opus 5.5 ($8 / $40 against $4 / $20 per
    million)" — the $4/$20 are Opus 5.5's, not Fable 5.2's, and must
    not compare against Fable's $8/$40). The subject is the model in
    the sentence's "than/as <Model>" comparison phrase, or — Worker B
    (v1.8.9 correction) — the model named just after the amount as
    "for <Model>" ("$10 / $50 for Claude Fable 5.1", "$1.00 for
    Astra"). Returns "" when the amount is not after an "against" or
    the sentence names no comparison model — the claim is then
    subject-less and partitions with the other subject-less prices of
    its tier."""
    before = sentence[:amount_start]
    if not re.search(r"\b(?:against|vs\.?)\b", before):
        return ""
    m = re.search(
        r"\b(?:than|as)\s+(" + _MODEL_TOKEN_RE.pattern + r")", before)
    if m:
        return _model_slug(m.group(1))
    after = sentence[amount_start:amount_start + 40]
    m = re.search(r"\bfor\s+(" + _MODEL_TOKEN_RE.pattern + r")", after)
    return _model_slug(m.group(1)) if m else ""



def _pricing_standard_subject(sentence: str, amount_start: int,
                              text_before: str = "") -> str:
    """The model a standard-tier (input/output/cached/...) price
    belongs to: the nearest model token before the amount in the
    sentence ("GPT-6.2 Sol, which costs $2 per million input
    tokens" is Sol's $2; "Claude Opus 5.5, which is priced at $4
    ..." is Opus 5.5's $4). Sentence-scoped, not clause-scoped:
    the model sits in the clause before the price clause in exactly
    these list sentences. v1.8.9 (run-20 gap 3): standard tiers
    were never split by subject, so three models' input prices
    (Neon $3, Sol $2, Opus $4) pooled under one pricing-input
    identity and read as a conflict. A price with no model token
    before it stays subject-less (fail-closed).
    Worker B (v1.8.9 correction): a model named as a comparison
    BASELINE is never the subject — "faster than Claude Fable 5.1
    and Claude Mythos 5.1, and are available at a lower price: $8"
    is Fable/Mythos 5.2's $8, not Mythos 5.1's (the nearest token
    before the amount). Baseline tokens are skipped; the nearest
    non-baseline token wins. A bare family name ("Fable's API
    price") resolves to the versioned model of the same family
    named earlier in the sentence — or, when the sentence was
    truncated at an abbreviation ("Nov. 9, cutting Fable's API
    price"), earlier in the document (text_before) — so the bare
    name and the versioned name meet instead of splitting. The old
    "against follows the amount" guard is gone: it blanked
    first-side prices too ("cached tokens for Fable 5.2 cost $0.20
    per million against $1.00" — the $0.20 IS Fable 5.2's);
    second-side prices are the against rule's job, and the pricing
    pass now routes them there first."""
    before = sentence[:amount_start]
    tokens = list(_MODEL_TOKEN_RE.finditer(before))
    best_m = None
    for m in reversed(tokens):
        if _model_token_is_baseline(before, m.start(), before[m.end():]):
            continue
        best_m = m
        break
    if best_m:
        best = best_m.group(1)
        # Bare family name: resolve to the versioned model of the
        # same family named earlier in the sentence, if any.
        if not re.search(r"\d", best):
            fam = best.strip().lower()
            for m in tokens:
                if m.start() >= best_m.start():
                    break
                tok = m.group(1)
                if re.search(r"\d", tok) \
                        and _model_slug(tok).startswith(fam + "-"):
                    best = tok
            if not re.search(r"\d", best) and text_before:
                # The sentence may have been truncated at an
                # abbreviation ("Nov. 9, ...") — look earlier in
                # the document for the versioned model.
                for m in _MODEL_TOKEN_RE.finditer(text_before):
                    tok = m.group(1)
                    if re.search(r"\d", tok) \
                            and _model_slug(tok).startswith(fam + "-"):
                        best = tok
        return _model_slug(best)
    m = re.search(r"\bfor\s+(" + _MODEL_TOKEN_RE.pattern + r")",
                  sentence[amount_start:amount_start + 40])
    if m:
        return _model_slug(m.group(1))
    return ""
# v1.8.5 (Nov 6): a tier word immediately before a $ amount — "input
# $15", "Input: $0.30" — is that amount's own label. Only whitespace
# or a colon may sit between the word and the $, so "output and $0.03"
# (the previous price's tier) never matches.
_BACKWARD_TIER_RE = re.compile(r"\b(input|output|cached|cache|batch|per[-\s]?(?:(?:million|1M)\s+)?(?:index\s+)?tasks?|fast)\b\s*:?\s*$", re.I)
_DOLLAR_RE = re.compile(r"\$\s?(\d[\d,\.]*)")

# ── Date claims (Sieve gap 2026-11-02: rollout stories live on dates) ──────
# Full dates normalize to ISO; bare years stay years — a year is not a
# date, and a full date must not also mint a year claim (else every dated
# doc trivially "shares" the year with every other dated doc).
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_ALT = (
    r"January|February|March|April|May|June|July|August|September|Sept|"
    r"October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|"
    r"Aug\.?|Sep\.?|Oct\.?|Nov\.?|Dec\.?"
)
_DATE_FULL_RE = re.compile(
    r"\b(" + _MONTH_ALT + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b"
    r"|\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + _MONTH_ALT + r")\s+(\d{4})\b"
    # ISO dates, with an optional time component (v1.8.6, P5): a bare
    # "2026-11-07T00:58:18Z" failed the old trailing \b (no word
    # boundary between the day digits and the "T"), so every ISO
    # timestamp was invisible to date extraction — the Nov 7 packet
    # lost both the SecurityWeek published/updated timestamps and the
    # TSN updated timestamp. The time is matched and masked with the
    # date; the date_key stays YYYY-MM-DD.
    r"|\b(\d{4})-(\d{2})-(\d{2})(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
    # v1.8.8 r2: slash dates ("2026/11/15") — the primary's release
    # date in run 17 never minted, so it never joined the shared-date
    # set (gap 11). Groups 10/11/12; the ISO branch's 7/8/9 are
    # untouched.
    r"|\b(\d{4})/(\d{2})/(\d{2})\b",
    re.I,
)
_YEAR_RE = re.compile(
    r"\b(?:in|from|by|during|starting|effective|early|late|mid)[\s\-]+(20\d{2})\b",
    re.I,
)
# Gaps build 2026-12-06 (G9c, Dec 6 run 37): a month-year date
# ("January 2027", "Jan 2027") — a release month is a real claim, and
# the Dec 6 weights date appears in four docs yet never minted: only
# full dates and bare years minted. Key "YYYY-MM", kind "month".
_DATE_MONTH_YEAR_RE = re.compile(
    r"\b(" + _MONTH_ALT + r")\s+(\d{4})\b",
    re.I,
)
# Gaps build 2026-12-08 (run-39 gap 4): numeric month-year
# ("Cohere Transcribe (03-2026)") — a release month in MM-YYYY
# form. Zero-padded month only: a bare "3-2026" could be a range.
_DATE_NUM_MONTH_YEAR_RE = re.compile(r"\b(0[1-9]|1[0-2])-(\d{4})\b")
# Gaps build 2026-12-10 (run-40/41 gaps 2/1): a month-day date
# ("December 15", "Oct. 9") — an event day with no year stated.
# Key "MM-DD", kind "month-day". The year is deliberately NOT
# inferred: a month-day claim is a day, and the reader can see
# which year the story sits in. Runs on the masked text (after
# full dates are masked), so "October 8, 2026" never re-mints as
# a month-day 10-08 — the full date owns that day.
_DATE_MONTH_DAY_RE = re.compile(
    r"\b(" + _MONTH_ALT + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b",
    re.I,
)


def _date_role(text: str, start: int, end: int) -> str:
    """Role of a date occurrence: event / published / updated / fetched /
    access / unknown, from the label cues around it.

    v1.8.6 (P5): dates are not one undifferentiated pile — a release
    heading date, a published_at timestamp, and a "Fetched 2026-11-08"
    feed header are different kinds of dates, and a shared date that is
    only ever a fetched date is a pipeline artifact, not a shared claim.
    The role is read off the nearest label cue in a window BEFORE the
    match; the window ends at the match, because a "Published: X,
    updated Y" header would otherwise let "updated" bleed into X's
    window and mislabel the published date. Anything without a cue
    is "unknown" — honest, not guessed.
    """
    window = text[max(0, start - 70):end].lower()
    # Nearest cue wins: the label closest to the match is the one that
    # labels it. A "Fetched" header in the previous sentence must not
    # outrank a "Published:" immediately before this date (the earlier
    # priority-order read did exactly that: "Fetched 2026-11-08.
    # Published: November 7, 2026." mislabeled November 7 as fetched).
    cues = (
        ("fetched", ("fetch",)),
        ("updated", ("updat",)),
        ("published", ("publish",)),
        ("access", ("access",)),
        ("event", ("heading date", "release")),
    )
    best_role = "unknown"
    best_pos = -1
    for role, words in cues:
        for word in words:
            pos = window.rfind(word)
            if pos > best_pos:
                best_pos = pos
                best_role = role
    return best_role


# Benchmark variant identity (Sieve gap 2026-11-06, v1.8.5): a benchmark
# claim is benchmark + variant + version + shot + metric + score + unit.
# "SWE-bench Pro" and "SWE-bench Verified" are different benchmarks that
# happen to share a family name — comparing their scores manufactures a
# conflict. The variant is the first qualifier token after the base
# benchmark name ("Pro", "Verified", "Diamond", "Standard", "Hard",
# "text", ...); "HumanEval+" carries its "+" as the variant. A claim
# that names no variant is variant "" and is compared provisionally,
# mirroring the shot-count gate. MATH vs MATH-500 stay one series (no
# "500" variant token); AIME year-variants (2024/2025) are not yet
# distinguished — both are documented limits.
_VARIANT_TOKENS = (
    "pro", "verified", "diamond", "standard", "hard", "text", "plus",
    "lite", "flash", "mini", "base", "instruct", "chat", "reasoning",
    # RC11 (run-28 gap 2): "SWE-bench Multilingual" is a variant, not a
    # different benchmark — without it the 77.00 multilingual score
    # pools with the 80.89 verified score under variant "".
    "multilingual",
)
_VARIANT_RE = re.compile(r"\b(" + "|".join(_VARIANT_TOKENS) + r")\b", re.I)


def _benchmark_variant(key: str, match_text: str, between_text: str = "", after_text: str = "") -> str:
    """Variant qualifier for a benchmark claim, or "" when unstated.

    match_text is the entity pattern's matched text ("GPQA Diamond",
    "SWE-bench Verified", "MMLU-Pro", "HumanEval+"); between_text is
    the fragment between the entity match and the value (inline/colon
    passes); after_text is up to ~20 chars after the entity match
    (reverse pass, where "(text)" follows the name). The FIRST qualifier
    token wins — it is the one attached to this benchmark's name, not a
    neighbour's. "+" in the match text means the "+" variant
    (HumanEval+ is a different test set from HumanEval). Non-benchmark
    keys have no variant.
    """
    if key not in _BENCHMARK_KEYS:
        return ""
    if "+" in match_text:
        return "+"
    m = _VARIANT_RE.search(match_text + between_text + after_text[:20])
    return m.group(1).lower() if m else ""


def _normalize_entity_key(fragment: str) -> Optional[Tuple[str, str, "re.Match[str]"]]:
    """Return (canonical_key, display_label, match) for the first matching entity pattern."""
    for pattern, key, label in _ENTITY_KEY_MAP:
        m = pattern.search(fragment)
        if m:
            return key, label, m
    return None


def _parse_value(raw: str) -> Optional[float]:
    """Parse a raw value string to float.

    Handles: "4.61%", "$68.43", "68.43/bbl", "4.25-4.75" (→ midpoint), "5,894".
    Returns None if unparseable.
    """
    clean = (raw
             .replace(",", "")
             .replace("$", "")
             .replace("/bbl", "")
             .replace("/oz", "")
             .strip())
    clean = re.sub(r"\s+per\s+(?:barrel|oz(?:ounce)?)", "", clean, flags=re.I).strip()
    # A sentence-final period is punctuation, not part of the number:
    # the extraction patterns' [\d,\.]* class eats it ("93.3."), and
    # float() rejects a two-dot literal. Strip it here (v1.8.1).
    clean = clean.rstrip(".")
    # Range: "4.25-4.75" or "4.25–4.75" → midpoint
    range_m = re.match(r"([+-]?\d+\.?\d*)[-–](\d+\.?\d*)", clean)
    if range_m:
        try:
            lo, hi = float(range_m.group(1)), float(range_m.group(2))
            return round((lo + hi) / 2.0, 5)
        except ValueError:
            pass
    try:
        return float(clean.rstrip("% "))
    except ValueError:
        return None


def _unit_of(raw: str) -> str:
    if "%" in raw:
        return "%"
    if "bps" in raw:
        return "bps"
    if "$" in raw or "/bbl" in raw or "/oz" in raw:
        return "$"
    return ""


# Benchmark entity keys — the only keys that carry a version. Arch review
# 2026-11-04: two claims must concern the same metric, subject, unit, AND
# benchmark version before they compare. A version token adjacent to the
# benchmark name is recorded; when both sides name versions and they
# differ, the pair is version-mismatched, never a conflict or an
# alignment. When neither side (or only one side) names a version,
# sameness cannot be disproven, so the pair still compares — the version
# field on each value lets the caller see what was (not) established.
_BENCHMARK_KEYS = frozenset({
    "gpqa", "swe-bench", "humaneval", "mmlu-pro", "mmlu", "mmmu", "aime",
    "gsm8k", "math", "arc-agi", "hle", "gdpx", "aa-lcr", "kingbench",
    # RC11 (run-28 gap 2): BFCL/FCL v4.
    "bfcl",
})
_VERSION_RE = re.compile(r"\bv(\d+(?:\.\d+)?)\b", re.I)
# A bare number followed by a count word is a count, not an unspecified
# unit. This is what the Nov 3 false conflict missed: the counts
# (206 tasks, 13 models) came through the inline pass, which had no
# count detection, so they read as unit "" and "compared" with 12%.
_COUNT_WORDS_RE = re.compile(
    r"\b(problems|questions|items|examples|tasks|samples|models|agents|systems|entries|runs)\b",
    re.I,
)


def _benchmark_version(key: str, window: str) -> str:
    if key not in _BENCHMARK_KEYS:
        return ""
    m = _VERSION_RE.search(window)
    return f"v{m.group(1)}" if m else ""


def _count_after(text: str, pos: int, window: int = 25) -> bool:
    return bool(_COUNT_WORDS_RE.search(text[pos:pos + window]))


# Shot counts (Arch review 2026-11-05, v1.8.1): a shot count is a
# measurement-condition attribute, not a performance result. A benchmark
# claim is approximately benchmark + model + benchmark version + shot
# count + metric + score + unit, with the source excerpt preserved
# (the claim's "context" field). "MMLU 5-shot: 93.3" yields score 93.3
# with shot_count=5 — never a claim of value 5. Word forms
# ("five-shot", "one-shot", "zero-shot") count the same as digits.
_SHOT_RE = re.compile(r"(\d+)\s*-\s*shot\b", re.I)
_SHOT_WORD_RE = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten)\s*-\s*shot\b", re.I)
_SHOT_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
               "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _shot_count_in_window(window: str) -> Optional[int]:
    """First shot count mentioned in a window, or None when unstated."""
    m = _SHOT_RE.search(window)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    m = _SHOT_WORD_RE.search(window)
    if m:
        return _SHOT_WORDS[m.group(1).lower()]
    return None


def _shot_count_for_match(text: str, m: "re.Match[str]", num_group: int) -> Optional[int]:
    """Shot count for one extracted claim.

    Prefer a shot count inside the claim's own matched fragment (the
    "5-shot" in "MMLU (EM) 5-shot: ERNIE 93.3"); only when the fragment
    carries none ("MMLU: 93.3 (5-shot)") fall back to the nearest shot
    mention in the surrounding ±80 chars. Taking the FIRST shot in a
    wide window is wrong: a table line's neighbours carry other
    benchmarks' shot counts (the Nov 5 card's HumanEval line sits
    under the GPQA 5-shot line, and must read 1-shot, not 5-shot).
    """
    frag = text[m.start():m.end()]
    shot = _shot_count_in_window(frag)
    if shot is not None:
        return shot
    win_start = max(0, m.start() - 80)
    win_end = m.end() + 80
    window = text[win_start:win_end]
    num_pos = m.start(num_group) - win_start
    best: Optional[int] = None
    best_dist: Optional[int] = None
    for regex, conv in ((_SHOT_RE, int), (_SHOT_WORD_RE, lambda w: _SHOT_WORDS[w.lower()])):
        for hit in regex.finditer(window):
            try:
                value = conv(hit.group(1))
            except (ValueError, KeyError):
                continue
            dist = abs(hit.start() - num_pos)
            if best_dist is None or dist < best_dist:
                best, best_dist = value, dist
    return best


# A bare number with an optional unit, for the setting-number rescan
# (v1.8.5): the same shape as the inline pass's value group, minus the
# entity prefix. The trailing lookahead blocks shot counts ("5-shot",
# "5 shot") so a rescan never mints a shot count as a score.
_RESCAN_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9@])([+-]?\$?\d[\d,\.]*(?:%|\s*bps|\s*/bbl|\s*/oz|\s+per\s+(?:barrel|oz)|\s*,\d{3})*)(?!\s*-?\s*shot\b)"
)


def _intervening_benchmark(span: str, key: str) -> str:
    """The first benchmark name in span that is not `key`, or "".

    Mapped names resolve via the entity map; phrase-list and
    CamelCase names are benchmarks in their own right — an unmapped
    one still owns its scores, so a rescan must not cross it. The
    entity's own name (same key) never counts."""
    hits = []
    for m in _GENERIC_BENCHMARK_PHRASE_RE.finditer(span):
        hits.append((m.start(), m.group(0)))
    for m in re.finditer(r"\b(" + _BENCHMARK_NAMES_RE + r")\b", span, re.I):
        hits.append((m.start(), m.group(0)))
    for m in _GENERIC_CAMEL_RE.finditer(span):
        if m.group(0).lower() not in _GENERIC_BENCH_ORG_STOPLIST:
            hits.append((m.start(), m.group(0)))
    for _pos, name in sorted(hits):
        norm = _normalize_entity_key(name)
        if norm and norm[0] == key:
            continue
        return name
    return ""


def _rescan_inline_score(text: str, m: "re.Match[str]", key: str, label: str, variant: str, _add) -> None:
    """After a setting number, find the real score later in the same line.

    "MMMU Pro (Standard 10) reaches 81.6 percent" — the inline pass
    meets the 10 first; the 81.6% is the score. Scan the rest of the
    line (up to 80 chars) for the next number that is not itself a
    setting or version number and not a following-benchmark score, and
    mint it under this entity and variant. At most 3 candidates; if
    none qualifies, the score stays invisible rather than manufacturing
    a claim.
    """
    line_end = text.find("\n", m.end())
    limit = m.end() + 80 if line_end == -1 else min(line_end, m.end() + 80)
    window = text[m.end():limit]
    tried = 0
    for nm in _RESCAN_NUMBER_RE.finditer(window):
        if tried >= 3:
            return
        tried += 1
        num_start = m.end() + nm.start(1)
        num_end = m.end() + nm.end(1)
        raw_val = nm.group(1).strip()
        if not raw_val or raw_val == ".":
            continue
        # RC11 (run-28 gap 2): the rescan must not cross another
        # benchmark name — "SWE-bench Verified, SWE-bench
        # Multilingual, Terminal-Bench 2.0 and 2.1 ... 69.66" lists
        # benchmarks; a number after the list belongs to a later
        # benchmark, not to the entity the scan started from. Stop.
        if _intervening_benchmark(text[m.start():num_start], key):
            return
        # RC11 (run-28 gap 2): a version-list continuation
        # ("Terminal-Bench 2.0 and 2.1") is another version, not a
        # score — skip it and keep looking.
        if re.search(r"\b\d\.\d\s+and\s*$", text[max(0, num_start - 12):num_start]):
            continue
        if _is_version_number(text, num_start):
            continue
        # v1.8.7: a model/benchmark version token ("Fable 5.2", "OSWorld
        # 2.1") is an identity, not a score — skip it and keep looking
        # for the real score later in the line.
        if _is_model_version_number(text, num_start, num_end):
            continue
        if _is_setting_number(text, num_start):
            continue
        if key in _BENCHMARK_KEYS and _is_following_benchmark_score(text, num_end):
            continue
        bare = _unit_of(raw_val) == ""
        count_after = bare and _count_after(text, num_end)
        # v1.8.7: the score belongs to the model named just before it
        # ("Fable 5.2 74.2%" is Fable 5.2's score) — record the
        # subject so two models' scores on one benchmark never lump.
        subject = _mapped_subject(text, num_start)
        # v1.8.10a (RC10a items 1–3): the rescanned score carries the
        # same identity as a directly-minted one — a denominator after
        # "out of", a bare endpoint adjective, a threshold qualifier.
        # ("KingBench 4 ... scored 33.2 out of 60" is minted here, via
        # the version-number rescan, not by the inline pass itself.)
        _out_m = re.match(r"\s+out\s+of\s+(\d+(?:\.\d+)?)",
                          text[num_end:num_end + 15])
        _add(key, label, raw_val, text[m.start():num_end],
             unit_override="count" if count_after else "",
             version=_benchmark_version(key, text[m.start():num_end]),
             shot_count=_shot_count_in_window(text[m.start():num_end]),
             variant=variant,
             subject=subject,
             denominator=_out_m.group(1) if _out_m else "",
             endpoint=_bare_endpoint(text[max(0, num_start - 30):num_start]),
             qualifier=_benchmark_qualifier(text, num_start),
             mode=_mode_in_line(text, num_start))
        return


# Market entities (Arch review 2026-11-05, v1.8.1): a market entity must
# have positive market context before it fires. Whole-word matching
# alone is not sufficient evidence of entity identity — a document
# about downloading language models must never acquire stock-market
# interpretations because a short financial abbreviation appears inside
# another word. The gate is document-level: a genuine market snapshot
# carries market vocabulary somewhere; a download page does not.
# Treasury yields and macro indicators (CPI/PPI/GDP) are NOT gated:
# their names cannot be confused with ordinary words.
_MARKET_ENTITY_KEYS = frozenset({
    "sp500", "nasdaq", "dow", "russell2000", "vix", "dxy",
    "eur-usd", "usd-jpy", "gold", "brent-crude", "wti-crude",
})
_MARKET_CONTEXT_RE = re.compile(
    r"\b(stock|stocks|market|markets|index|indices|trading|traded|"
    r"shares?|investors?|exchange|nyse|nasdaq|dow\s+jones|djia|"
    r"points|futures|equities|bonds?|yields?|"
    r"treasury|treasuries|crude|oil|wall\s+street|s&p)\b",
    re.I,
)


# Model tokens (v1.8.7, Arch gate point 1): a model name is an
# identity, not a measurement. "Fable 5.2", "Opus 5.5", "Gemini 4
# Carbon", "GPT-6 Astra", "Claude Opus 5.5", "Astra", "Carbon" — the
# version digits belong to the name and must never mint as a score,
# a cost, or a count. A bare capitalized word ("Cyber", "Sol") is NOT
# a model token on its own — it only counts attached to a versioned
# name ("GPT-6 Cyber", "GPT-5.6 Sol") — so "Cyber Verification
# Program" never becomes a subject.
_MODEL_FAMILY_WORDS = frozenset({
    "fable", "mythos", "opus", "sonnet", "gemini", "astra", "carbon",
    "argon", "neon", "hydrogen",
    "gpt", "claude", "grok", "llama", "mistral", "qwen", "deepseek",
    "inkling", "ernie", "kimi",
})
_MODEL_TOKEN_RE = re.compile(
    r"\b((?:Claude\s+)?(?:Fable|Mythos|Opus|Sonnet|Gemini|Grok|Llama|Mistral|Qwen|DeepSeek|Inkling|ERNIE|Astra|Carbon|Argon|Neon|Hydrogen|GigaChat|Bison|Decider|GLM)"
    # RC11 (runs 28–30): a version may carry a "V" prefix ("DeepSeek
    # V4 Flash", "GigaChat 4") and a trailing size letter ("Bison
    # 31B") or word ("Flash", "Ultra"); hyphenated versioned names
    # ("Celeris-1.1", "LingSante-3.1-flash") and lowercase-letter
    # versions ("d1.3-ultra") are model tokens too — without them
    # those models never own a subject, so their prices and scores
    # pool under subject "". The version separator may also be a
    # hyphen ("GLM-5.3", "Qwen-3.5") — without it GLM-5.3's 86.67
    # reads as the flagship's score.
    r"(?:[\s-][Vv]?\d+(?:\.\d+)?[A-Za-z]?(?:\s+(?:Astra|Carbon|Argon|Neon|Hydrogen|Cyber|Sol|Flash|Ultra))?)?"
    r"|GPT-?\d+(?:\.\d+)?(?:\s+(?:Astra|Carbon|Cyber|Sol))?"
    r"|Kimi\s+K\d+(?:\.\d+)?"
    r"|(?:Celeris|LingSante)-\d+(?:\.\d+)?(?:-[A-Za-z]+)?"
    r"|[a-z]\d+(?:\.\d+)?-(?:ultra|flash|mini|pro|lite|base|chat|instruct))\b"
)
# v1.8.10b (RC10b, run-26 gap 3 follow-on): Kimi is a real model
# family (Moonshot AI — Kimi K2, Kimi K3.1), and "Kimi K3.1" matched
# neither the model-token regex nor the product regex, so the
# sentence "Kimi K3.1 ... scores higher on Terminal-Bench 4.1 (59.7
# against 50.0)" fell through to the bare family-word path and read
# the 59.7 as Opus's. The K-number version ("K3.1") needs its own
# alternative — the generic version pattern is digits-only.
# A token that can OWN a version number: a model token, a CamelCase
# benchmark name (FrontierCode, OSWorld, RoboDojo), or a hyphenated
# benchmark name (CL-Bench, Terminal-Bench-Science). A single
# Titlecase word ("Fable", "Opus") is a model token, not a
# version-owner on its own — the model-token regex covers those.
_VERSION_OWNER_RE = re.compile(
    r"(?:[A-Z][a-z]+(?:[A-Z][a-z]+)+|[A-Z]{2,}[A-Za-z0-9._-]*"
    r"|[A-Z][A-Za-z0-9._-]*-[A-Z][A-Za-z0-9._-]*)\s*$"
)
# A "Model Version %" pair inside a table row. Defined here because
# it embeds the model-token pattern, which is defined just above.
_TABLE_PAIR_RE = re.compile(_MODEL_TOKEN_RE.pattern + r"\s+(\d+\.?\d*\s*%)")


def _model_slug(token: str) -> str:
    """Canonical slug for a model token ("Claude Opus 5.5" -> "opus-5-5").
    Bare display names resolve to their one unambiguous full model:
    "Astra" is GPT-6 Astra, "Carbon" is Gemini 4 Carbon, "Argon" is
    Gemini 4 Argon, "Neon" is Gemini 4 Neon, "Hydrogen" is Gemini 4
    Hydrogen — a bare "Astra 42.8%" and a "GPT-6 Astra 42.8%"
    are the same model's score, not two subjects. Versioned names
    (Opus, Sonnet, Fable) are ambiguous across versions and are NOT
    aliased."""
    token = re.sub(r"^claude\s+", "", token.strip(), flags=re.I)
    slug = re.sub(r"[^a-z0-9]+", "-", token.lower()).strip("-")
    return {"astra": "gpt-6-astra", "carbon": "gemini-4-carbon",
            "argon": "gemini-4-argon", "neon": "gemini-4-neon",
            "hydrogen": "gemini-4-hydrogen"}.get(slug, slug)


def _model_token_before(text: str, num_start: int, window: int = 40) -> str:
    """The model token immediately before a number (only whitespace
    between), or "" when none. Used to give a table-row score its
    measured subject ("Fable 5.2 74.2%" is Fable 5.2's score)."""
    before = text[max(0, num_start - window):num_start]
    best = ""
    for m in _MODEL_TOKEN_RE.finditer(before):
        if before[m.end():].strip() == "":
            best = m.group(1)
    return best


_DESIGNATED_MODEL_RE = re.compile(
    r"\b(?:the\s+)?(\d+)B\s+model\b|\b(?:the\s+)?(compact|small)\s+model\b", re.I)


def _mapped_subject(text: str, num_start: int) -> str:
    """The measured subject for a mapped claim: the model token
    immediately before the number, else a size/designation model
    ("the 37B model", "the compact model") named earlier in the
    same line. A designation only counts when the document also
    names a LARGER size-designated model — the flagship (708B) is
    the default subject and stays unstated, so its figures still
    meet the primary's; only the smaller variant partitions apart
    (RC11, run-28 gap 2: the 37B model's 70.80/72.00 and GLM-5.3's
    86.67 must not pool with the flagship's 80.89/79.55, or the
    "one source reports several values" gap swallows both the
    BFCL conflict and the SWE-bench alignment). Returns the
    subject slug, or ""."""
    model_tok = _model_token_before(text, num_start)
    if model_tok:
        return _model_slug(model_tok)
    # Same-clause model token: "the same table lists GLM-5.3 at
    # 86.67" names the model a few words before the number ("at"
    # between) — the adjacent-token rule misses it. Only within the
    # current clause (cut at the last sentence boundary) and within
    # 25 chars of the number, so a rival named in an earlier
    # sentence ("...for GigaChat 3.5. Its reported Reasoning results
    # also include 80.89%...") never becomes the subject.
    clause_start = max(0, num_start - 80)
    for m in re.finditer(r"[.!?;]\s+(?=[A-Z])|\n", text[clause_start:num_start]):
        clause_start = clause_start + m.end()
    clause = text[clause_start:num_start]
    best_tok = ""
    for m in _MODEL_TOKEN_RE.finditer(clause):
        if num_start - (clause_start + m.end()) <= 25:
            best_tok = m.group(1)
    if best_tok:
        return _model_slug(best_tok)
    line_start = text.rfind("\n", 0, num_start) + 1
    before = text[max(line_start, num_start - 300):num_start]
    best = None
    for m in _DESIGNATED_MODEL_RE.finditer(before):
        best = m
    if best is None:
        return ""
    if best.group(2):
        return best.group(2).lower() + "-model"
    size = int(best.group(1))
    sizes = [int(m.group(1)) for m in
             re.finditer(r"\b(\d+)B\s+model\b", text)]
    if sizes and size < max(sizes):
        return f"{size}b-model"
    return ""


def _is_model_version_number(text: str, num_start: int, num_end: int) -> bool:
    """True when a number is a version token of a model/benchmark name,
    not a value. The number must be version-shaped — a dotted d.d
    ("5.2", "2.1", "1.0") or a bare integer ("4" in "Gemini 4") —
    with no unit or currency suffix, and a model token or a
    version-owner token (CamelCase/hyphenated benchmark name)
    immediately before it. A percentage ("42.8%") or a price
    ("$0.30") is never a version, whatever precedes it."""
    raw = text[num_start:num_end].rstrip(",.")
    if raw.endswith("%") or "$" in raw:
        return False
    if not re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return False
    if "." in raw:
        # Dotted: only single-digit parts read as a version
        # ("5.2", "2.1"); "48.5" and "61.82" are measurements.
        if not re.fullmatch(r"\d\.\d", raw):
            return False
    before = text[max(0, num_start - 40):num_start]
    for m in _MODEL_TOKEN_RE.finditer(before):
        if before[m.end():].strip() == "":
            return True
    if _VERSION_OWNER_RE.search(before):
        return True
    return False


_VERSION_PREFIX_RE = re.compile(r"(?:\bv|version)\s*$", re.I)


def _is_version_number(text: str, num_start: int) -> bool:
    """True when a matched number is a version token, not a value.

    "GDPx v1.0" must not mint a claim of value 1.0: the digits belong
    to the version, and the version is recorded on the real claim (if
    any) instead. Without this, every versioned benchmark mention
    injects a spurious 1.0/2.0 claim into the comparison.
    """
    return bool(_VERSION_PREFIX_RE.search(text[max(0, num_start - 10):num_start]))


# v1.8.5 (Nov 6): a number that is the score OF a following benchmark
# ("82.2% on SWE-bench Verified", "44.1% on Humanity's Last Exam",
# "13.1% on Terminal-Bench 4.0") belongs to that following name, not
# to the entity the forward scan started from. The reverse pass mints
# it correctly (or it stays invisible when the following benchmark is
# unmapped) — the forward pass must not claim it for the wrong
# benchmark. Benchmark keys only, and scoped to the demonstrated
# failure: day/month names after "on" are excluded (a date is not a
# benchmark), "on the…" never triggers, and a sentence break between
# the number and the "on" blocks the guard (only spaces/tabs may
# intervene, no period or newline).
_FOLLOWING_BENCH_RE = re.compile(
    r"[ \t]*(?:percent[ \t]+)?on[ \t]+"
    r"(?!Monday\b|Tuesday\b|Wednesday\b|Thursday\b|Friday\b|Saturday\b|Sunday\b"
    r"|January\b|February\b|March\b|April\b|May\b|June\b|July\b|August\b"
    r"|September\b|October\b|November\b|December\b)"
    r"[A-Z]"
)


def _is_following_benchmark_score(text: str, num_end: int) -> bool:
    """True when a matched number is the score of a following benchmark."""
    return bool(_FOLLOWING_BENCH_RE.match(text, num_end))


def _number_in_benchmark_parens(text: str, num_start: int) -> bool:
    """True when a number sits in a benchmark's parenthesized score
    ("RiemannBench (84.0%)") — the number belongs to the benchmark
    named before the open paren, not to a benchmark named after it
    in the same sentence. v1.8.9 (run-20 gap 6): the reverse pass
    claimed the 84.0% for HLE because "HLE-Diamond" followed it,
    while its own benchmark sat in the parens before it.
    RC11 (run-28 gap 2): the paren need not be immediately before
    the number — "LiveCodeBench v6 (85.00% against 65.00%)" puts
    the rival's figure inside the same parens, two numbers in, so
    walk back to the nearest unmatched "(" (up to 120 chars)."""
    depth = 0
    open_pos = -1
    for i in range(num_start - 1, max(-1, num_start - 121), -1):
        ch = text[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                open_pos = i
                break
            depth -= 1
    if open_pos == -1:
        return False
    before = text[max(0, open_pos - 40):open_pos]
    m = re.search(r"([A-Za-z][\w\-']*(?:\s+[A-Za-z][\w\-']*){0,2})\s*$", before)
    if not m:
        return False
    name = m.group(1)
    if _generic_benchmark_phrase(name):
        return True
    if re.search(r"\b(" + _BENCHMARK_NAMES_RE + r")\b", name, re.I):
        return True
    cm = _GENERIC_CAMEL_RE.search(name)
    return bool(cm and cm.group(0).lower() not in _GENERIC_BENCH_ORG_STOPLIST)


def _number_followed_by_benchmark(text: str, num_end: int) -> bool:
    """True when a matched number is directly followed by a benchmark
    name ("the 84.0% RiemannBench result") — the number is that
    benchmark's score, not the preceding entity's. v1.8.9 (run-20
    gap 6): the forward inline pattern claimed the 84.0% for HLE
    (named earlier in the sentence) although RiemannBench follows
    it. The reverse pass cannot mint it (RiemannBench is unmapped),
    so the generic pass owns it; the preceding entity must not claim
    it. Org names are excluded by the stoplist, so "71.3% DeepMind
    reports" never trips it."""
    after = text[num_end:num_end + 40]
    m = re.match(r"\s+", after)
    rest = after[m.end():] if m else after
    # A model token is a measured system, not a benchmark — "MMLU
    # (EM) 5-shot: ERNIE 93.3, DeepSeek-V4-Flash 89.4" must not read
    # DeepSeek as the following benchmark (v1.8.9: the guard as first
    # written swallowed the MMLU 93.3 this way).
    if _MODEL_TOKEN_RE.match(rest):
        return False
    if _GENERIC_BENCHMARK_PHRASE_RE.match(rest):
        return True
    cm = _GENERIC_CAMEL_RE.match(rest)
    return bool(cm and cm.group(0).lower() not in _GENERIC_BENCH_ORG_STOPLIST)


# v1.8.5 (Nov 6): a bare number that is a measurement setting, not a
# result — "MMMU Pro (Standard 10)" — the 10 is the setting, and the
# score (81.6%) comes later in the same line. Minting the 10 as a
# claim manufactures a conflict with the real score. A number
# immediately preceded by a setting word is a setting, not a value.
_SETTING_WORD_BEFORE_RE = re.compile(r"(standard|example|sample)\s*$", re.I)


def _is_setting_number(text: str, num_start: int) -> bool:
    """True when a number is a measurement setting, not a score."""
    return bool(_SETTING_WORD_BEFORE_RE.search(text[max(0, num_start - 24):num_start]))


def _label_regex(label: str) -> str:
    """Regex for an entity label with flexible whitespace ("S&P 500" etc.)."""
    tokens = [re.escape(t) for t in re.split(r"\s+", label.strip()) if t]
    return r"\s+".join(tokens)


def _has_explicit_absence(text: str, label: str) -> bool:
    """True when the text EXPLICITLY says this entity is absent.

    Only explicit absence language naming the entity counts: "no <entity>
    row", "<entity> not listed/shown/included/present/available", "without
    a <entity> row". A document that merely lacks the entity is NOT
    evidence of absence — that is NOT_OBSERVED, never EXPLICITLY_ABSENT
    (Arch design note 2026-11-01).
    """
    lr = _label_regex(label)
    patterns = [
        rf"\bno\s+(?:separate\s+)?{lr}\s+row\b",
        rf"\b{lr}\s+not\s+(?:listed|shown|included|present|available)\b",
        rf"\bwithout\s+(?:a\s+)?{lr}\s+row\b",
    ]
    return any(re.search(p, text, re.I) for p in patterns)


def extract_date_claims(text: str) -> List[Dict]:
    """Extract normalized date claims from text.

    Full dates → ISO "YYYY-MM-DD" (kind "date"); bare years → "YYYY"
    (kind "year"). A full date never also mints a year claim: the year
    inside "February 1, 2027" is part of that date, not a separate
    year-only claim, or every dated document would trivially share every
    year with every other dated document. Deduplicates on date_key.
    Returns [{date_key, date_label, kind, raw, context}] — full-date
    claims also carry date_role / date_roles (v1.8.6, P5, see
    _date_role): a document that mentions the same date more than once
    — e.g. the AI Weekly feed's 2026-11-08 as published, updated AND
    fetched — contributes one claim per date_key, with every role it
    holds. A date that is only ever "fetched" is a pipeline artifact,
    not a shared claim.
    """
    claims: List[Dict] = []
    seen: set = set()
    # Mask full-date spans so the year pass cannot re-read their years.
    masked = list(text)
    for m in _DATE_FULL_RE.finditer(text):
        if m.group(7):
            year, month, day = int(m.group(7)), int(m.group(8)), int(m.group(9))
        elif m.group(10):
            # v1.8.8 r2: slash date (YYYY/MM/DD).
            year, month, day = int(m.group(10)), int(m.group(11)), int(m.group(12))
        elif m.group(1):
            month = _MONTHS[m.group(1).lower().rstrip(".")]
            day, year = int(m.group(2)), int(m.group(3))
        else:
            day = int(m.group(4))
            month = _MONTHS[m.group(5).lower().rstrip(".")]
            year = int(m.group(6))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            continue
        key = f"{year:04d}-{month:02d}-{day:02d}"
        role = _date_role(text, m.start(), m.end())
        if key in seen:
            for c in claims:
                if c["date_key"] == key and role not in c["date_roles"]:
                    c["date_roles"].append(role)
            continue
        seen.add(key)
        for i in range(m.start(), m.end()):
            masked[i] = " "
        claims.append({
            "date_key":   key,
            "date_label": key,
            "kind":       "date",
            "raw":        m.group(0).strip(),
            "context":    text[max(0, m.start() - 40):m.end() + 40].strip()[:120],
            "date_role":  role,
            "date_roles": [role],
        })
    masked_text = "".join(masked)
    # Gaps build 2026-12-06 (G9c): month-year dates, on the masked
    # text so a full date's month never re-mints ("3 December 2026"
    # is masked above, so "December 2026" inside it cannot match).
    # The span is masked too, so the year pass below cannot re-read
    # the month's year as a bare-year claim — same rule as full dates.
    for m in _DATE_MONTH_YEAR_RE.finditer(masked_text):
        month = _MONTHS[m.group(1).lower().rstrip(".")]
        year = int(m.group(2))
        key = f"{year:04d}-{month:02d}"
        role = _date_role(text, m.start(), m.end())
        if key in seen:
            for c in claims:
                if c["date_key"] == key and role not in c.get("date_roles", []):
                    c.setdefault("date_roles", []).append(role)
            continue
        seen.add(key)
        for i in range(m.start(), m.end()):
            masked[i] = " "
        claims.append({
            "date_key":   key,
            "date_label": key,
            "kind":       "month",
            "raw":        m.group(0).strip(),
            "context":    text[max(0, m.start() - 40):m.end() + 40].strip()[:120],
            "date_role":  role,
            "date_roles": [role],
        })
    masked_text = "".join(masked)
    # Gaps build 2026-12-08 (run-39 gap 4): numeric month-year
    # ("Cohere Transcribe (03-2026)") — a release month in MM-YYYY
    # form, the same month claim as the named form above, same key
    # shape, same masking so the year pass below cannot re-read the
    # month's year as a bare-year claim.
    for m in _DATE_NUM_MONTH_YEAR_RE.finditer(masked_text):
        month = int(m.group(1))
        year = int(m.group(2))
        key = f"{year:04d}-{month:02d}"
        role = _date_role(text, m.start(), m.end())
        if key in seen:
            for c in claims:
                if c["date_key"] == key and role not in c.get("date_roles", []):
                    c.setdefault("date_roles", []).append(role)
            continue
        seen.add(key)
        for i in range(m.start(), m.end()):
            masked[i] = " "
        claims.append({
            "date_key":   key,
            "date_label": key,
            "kind":       "month",
            "raw":        m.group(0).strip(),
            "context":    text[max(0, m.start() - 40):m.end() + 40].strip()[:120],
            "date_role":  role,
            "date_roles": [role],
        })
    masked_text = "".join(masked)
    # Gaps build 2026-12-10 (run-40/41 gaps 2/1): month-day dates
    # ("December 15", "Oct. 9") — an event day with no year stated.
    # Key "MM-DD", kind "month-day". Runs on the masked text, so a
    # full date's day never re-mints, and the span is masked so the
    # year pass below cannot re-read anything inside it. The day is
    # validated (1–31); a month-day that duplicates a full date's
    # month-day in the same doc is the same day, not a second claim
    # — the dedup below keeps the full date's claim.
    for m in _DATE_MONTH_DAY_RE.finditer(masked_text):
        month = _MONTHS[m.group(1).lower().rstrip(".")]
        day = int(m.group(2))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            continue
        key = f"{month:02d}-{day:02d}"
        role = _date_role(text, m.start(), m.end())
        if key in seen:
            for c in claims:
                if c["date_key"] == key and role not in c.get("date_roles", []):
                    c.setdefault("date_roles", []).append(role)
            continue
        seen.add(key)
        for i in range(m.start(), m.end()):
            masked[i] = " "
        claims.append({
            "date_key":   key,
            "date_label": key,
            "kind":       "month-day",
            "raw":        m.group(0).strip(),
            "context":    text[max(0, m.start() - 40):m.end() + 40].strip()[:120],
            "date_role":  role,
            "date_roles": [role],
        })
    masked_text = "".join(masked)
    for m in _YEAR_RE.finditer(masked_text):
        key = m.group(1)
        if key in seen:
            continue
        seen.add(key)
        claims.append({
            "date_key":   key,
            "date_label": key,
            "kind":       "year",
            "raw":        m.group(0).strip(),
            "context":    text[max(0, m.start() - 40):m.end() + 40].strip()[:120],
        })
    return claims


# ── Timeline reconciliation (Arch review 2026-11-04) ───────────────────────
# A SEPARATE DIAGNOSTIC, not a conflict channel. Rollout stories live on
# dates, and "February 1, 2027" vs "early 2027" vs "in the coming months"
# are not necessarily contradictory — they may describe different stages,
# or the same stage at different precisions. This channel extracts the
# event-adjacent date expressions per doc and flags shared-year frames
# where expressions differ, so a caller can ask for clarification instead
# of inheriting a false conflict (or a false agreement from a shared year).
_VAGUE_TIMING_RE = re.compile(
    r"\b(in the coming (?:weeks|months)|coming (?:weeks|months)|"
    r"later this year|later next year)\b",
    re.I,
)


def _timeline_expressions(text: str) -> List[Dict]:
    """Timeline expressions in one doc: exact dates, year-only claims, vague phrases."""
    exprs: List[Dict] = []
    for c in extract_date_claims(text):
        exprs.append({
            "expression": c["date_label"],
            # Gaps build 2026-12-06 (G9c): month precision is its own
            # tier — "January 2027" is not a year-only claim.
            "precision": ("exact" if c["kind"] == "date"
                          else "month_only" if c["kind"] == "month"
                          else "year_only"),
            "raw": c["raw"],
        })
    for m in _VAGUE_TIMING_RE.finditer(text):
        exprs.append({"expression": m.group(0), "precision": "vague", "raw": m.group(0)})
    return exprs


def reconcile_timelines(analyzed_docs: List[Dict]) -> List[Dict]:
    """Flag shared-year frames where timeline expressions differ.

    A doc participates in a year frame through its exact dates in that
    year or its year-only claims; its vague phrases ("coming months")
    ride along on every frame it participates in. A frame fires only
    when 2+ docs participate AND their expressions are not all
    identical — same date at same precision is agreement, not a note.
    Returns [{year, docs: {name: [expressions]}, note}].
    """
    per_doc = [_timeline_expressions(doc.get("text", "")) for doc in analyzed_docs]
    doc_years: List[set] = []
    for exprs in per_doc:
        years = set()
        for e in exprs:
            if e["precision"] == "exact":
                years.add(e["expression"][:4])
            elif e["precision"] == "year_only":
                years.add(e["expression"])
        doc_years.append(years)
    shared_years: set = set()
    for i in range(len(analyzed_docs)):
        for j in range(i + 1, len(analyzed_docs)):
            shared_years |= (doc_years[i] & doc_years[j])
    notes: List[Dict] = []
    for year in sorted(shared_years):
        docs_with: Dict[str, List[Dict]] = {}
        for idx, doc in enumerate(analyzed_docs):
            if year not in doc_years[idx]:
                continue
            exprs = [e for e in per_doc[idx]
                     if (e["precision"] == "exact" and e["expression"].startswith(year))
                     or (e["precision"] == "year_only" and e["expression"] == year)
                     or e["precision"] == "vague"]
            if exprs:
                docs_with[doc.get("source_name", f"doc_{idx + 1}")] = exprs
        if len(docs_with) < 2:
            continue
        distinct = {(e["expression"], e["precision"]) for es in docs_with.values() for e in es}
        if len(distinct) <= 1:
            continue
        notes.append({
            "year": year,
            "docs": docs_with,
            "note": (
                "Timeline expressions for this year differ in date or precision "
                "across sources; they may describe different stages, not a "
                "disagreement. Needs clarification, not a conflict."
            ),
        })
    return notes


# ── Public API ────────────────────────────────────────────────────────────────

# Context-window claims (RC11, run-30 gap A1): a model's context
# window is a comparable figure ("| Context window | 1M tokens |"
# vs "max_position_embeddings to 262,144"), but the generic pass
# mints it as a bare task_count/tokens claim with no identity, so a
# 1M-vs-262,144 disagreement never surfaces. This dedicated pass
# mints key "context-window" (unit tokens) from three shapes only:
# a config assignment, a "context window/length ... N tokens"
# statement, and an "N-token (context) window". A line that states
# two windows ("Maximum context length 262,144 vs 1,048,576" — the
# run-28 Table 1 row, GigaChat 3.5 vs GigaChat 4) is skipped whole:
# the pair is ambiguous without the row's column mapping, and the
# two models' windows must never pool. Markdown headings are skipped
# too ("## Where the 1M context claim gets fuzzy" is a heading about
# the claim, not a window statement).
_CONTEXT_WINDOW_NUM = r"(\d[\d,]*(?:\.\d+)?[MK]?)"
_CONTEXT_WINDOW_RES = (
    re.compile(r"max_position_embeddings\s*(?:to|=|:)\s*" + _CONTEXT_WINDOW_NUM, re.I),
    re.compile(r"context\s+(?:window|length)\b[^.\n]{0,40}?\b" + _CONTEXT_WINDOW_NUM + r"\s*tokens?\b", re.I),
    re.compile(_CONTEXT_WINDOW_NUM + r"\s*-\s*token\s+(?:context\s+)?window\b", re.I),
)
_CONTEXT_WINDOW_VS_RE = re.compile(r"\d[\d,]*\s+vs\s+\d", re.I)


def _context_window_value(raw: str) -> Optional[float]:
    """A context-window surface ("1M", "262,144", "1,048,576") as a
    token count, or None. The raw surface is kept as raw_value (see
    the _add call) so the generic pass's (sentence, value) dedup
    still sees the original text."""
    clean = raw.replace(",", "").strip()
    if not clean:
        return None
    mult = 1.0
    if clean[-1] in ("M", "m"):
        mult, clean = 1_000_000.0, clean[:-1]
    elif clean[-1] in ("K", "k"):
        mult, clean = 1_000.0, clean[:-1]
    try:
        return float(clean) * mult
    except ValueError:
        return None


# A stock exchange can be the venue of a listing without being a measured index.
_VENUE_MENTION = re.compile(
    r"\bNasdaq(?:\s+Global\s+(?:Select\s+)?Market|\s+debut|\s+under\s+(?:the\s+)?(?:ticker|symbol))\b", re.I)
_SINCE_INDEX = re.compile(
    r"\b(since\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}(?:,?\s+\d{4})?)\s*,\s*(?:the\s+)?$", re.I)
_SINCE_AFTER = re.compile(
    r"^\s+(since\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}(?:,?\s+\d{4})?)\b", re.I)


def _windowed_index(key, label, text, index_start, value_end):
    if key in ("sp500", "nasdaq", "dow"):
        window = (_SINCE_INDEX.search(text[max(0, index_start-72):index_start])
                  or _SINCE_AFTER.match(text[value_end:value_end+64]))
        if window:
            period = window.group(1).lower().replace(".", "")
            return f"{key}|{period}", f"{label} ({period})"
    return key, label


_DEBUT_CLOSE = re.compile(
    r"\b(?:closed its first (?:day|session) at|(?:finished|ended) its first (?:day|session)[^.!?\n]{0,80}?, closing at)\s*"
    r"\$(\d+(?:\.\d{1,2})?)\s+(?:a|per) share\b", re.I)
# IPO offer price (v1.8.10, RC10 run-23 gap 3): "<Org> priced its
# initial public offering ... at $83.00 per share" — the offer price
# is the close's natural pair (the +17% first-day story) and the
# pricing pass only ever saw it as an unresolved tier. The issuer
# group may swallow a leading sentence starter ("Today Anthropic")
# — the loop strips those words before keying.
_DEBUT_OFFER = re.compile(
    r"\b([A-Z][A-Za-z0-9&.'-]{1,30}(?:\s+[A-Z][a-z][A-Za-z0-9&.'-]{0,29}){0,2})"
    r"(?:,\s*(?:PBC|Inc\.?|Corp\.?|Ltd\.?))?\s+priced\s+(?:its|the)\s+"
    r"(?:initial\s+public\s+)?offering\b[^.!?\n]{0,150}?\bat\s+"
    r"\$(\d+(?:\.\d{1,2})?)\s+per share\b", re.I)
_DEBUT_OFFER_STARTERS = ("today", "yesterday", "on", "this", "the", "in",
                         "after", "following")
_LISTING_NAME = re.compile(
    r"(?:^|[.!?]\s+)([A-Z][\w-]*(?: [A-Z][\w-]*){0,3})(?: (?:finished|ended) its first (?:day|session)|, [^.!?]{1,90}? made its (?:Nasdaq|NYSE) debut)")


def extract_numeric_claims(
    text: str,
    dropped_out: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Extract normalized numeric claims from text.

    Returns a list of::

        {
          "entity_key":    "10yr-treasury-yield",
          "entity_label":  "10-Year Treasury Yield",
          "raw_value":     "4.61%",
          "numeric_value": 4.61,
          "unit":          "%",
          "shot_count":    5,        # benchmark claims only; None when unstated
          "variant":       "",       # benchmark variant ("pro", "verified", ...); "" when unstated (v1.8.5)
          "context":       "10-Year Treasury Yield: 4.61%",
        }

    Deduplicates on (entity_key, numeric_value, variant) pairs (v1.8.5:
    the same key and value in different variants are different claims).
    When the same entity + value is mentioned twice and only one
    mention states a shot count, the surviving claim keeps the stated
    count — the condition is evidence, not a second claim.

    Market claims dropped by the context gate (v1.8.1) are appended to
    *dropped_out* when the caller passes a list, so the caller can
    audit the drop instead of silently losing the evidence.

    The claim's "context" field preserves the source excerpt (Arch
    review 2026-11-05: each stage preserves the evidence supporting
    its decisions).
    """
    claims: List[Dict] = []
    seen: Dict[Tuple, int] = {}  # (entity_key, numeric_value, variant, subject, era, effort) -> index into claims
    dropped: List[Dict] = []

    def _add(key: str, label: str, raw_val: str, context: str, unit_override: str = "",
             version: str = "", shot_count: Optional[int] = None, variant: str = "",
             subject: str = "", era: str = "", effort: str = "",
             denominator: str = "", endpoint: str = "", qualifier: str = "",
             mode: str = "", facet: str = "",
             numeric_value: Optional[float] = None) -> None:
        # RC11 (run-28 gap 2): numeric_value overrides _parse_value
        # when the raw surface does not parse ("1M" -> 1,000,000 for
        # the context-window pass) — the raw surface is kept as
        # raw_value, so generic-pass dedup by (sentence, value) still
        # sees the original text.
        numeric = numeric_value if numeric_value is not None else _parse_value(raw_val)
        if numeric is None:
            return
        if key == "nasdaq" and _VENUE_MENTION.search(context):
            dropped.append(dict(entity_key=key, entity_label=label, raw_value=raw_val.strip(),
                                reason="exchange named as a listing venue"))
            return
        # Gaps build 2026-12-10 (run-41 gap 3): an index NAME is not
        # a value — "Nasdaq-100" mints a nasdaq claim of 100.0, "S&P
        # 500" a 500.0, "Russell 2000" a 2000.0, from the number
        # inside the name. Same class as the venue guard above: the
        # number belongs to the name, not to a measurement. A real
        # index level of exactly 100/500/2000 with the name in the
        # context is not a plausible reading (the indices trade in
        # the thousands), so the drop is safe.
        _INDEX_NAME_NUMBERS = {"nasdaq": (100.0, r"\bNasdaq-100\b"),
                               "sp500": (500.0, r"\bS&P 500\b"),
                               "russell2000": (2000.0, r"\bRussell 2000\b")}
        if key in _INDEX_NAME_NUMBERS:
            _idx_val, _idx_re = _INDEX_NAME_NUMBERS[key]
            if numeric == _idx_val and re.search(_idx_re, context):
                dropped.append(dict(entity_key=key, entity_label=label,
                                    raw_value=raw_val.strip(),
                                    reason="index name, not a value"))
                return
        # Market-context gate (v1.8.1, gap 3): a market entity with no
        # positive market context anywhere in the document is not a
        # claim at all. Record the drop for the caller to audit.
        if key in _MARKET_ENTITY_KEYS and not _MARKET_CONTEXT_RE.search(text):
            dropped.append({
                "entity_key":   key,
                "entity_label": label,
                "raw_value":    raw_val.strip(),
                "reason":       "no positive market context in document",
            })
            return
        unit    = unit_override or _unit_of(raw_val)
        # v1.8.5: a claim is key + value + variant. Two claims for the
        # same key and value in different variants are DIFFERENT claims
        # (Pro vs Verified) and must not dedup into one.
        # v1.8.7: the same key and value for different measured
        # subjects (Fable 5.2 vs Opus 5.5 on one benchmark) or
        # different price eras (current vs prior vs unknown) are
        # DIFFERENT claims too — the dedup key carries subject and era.
        # v1.8.8: the same per-task price at different thinking
        # levels (high vs medium) is a DIFFERENT claim too — the
        # dedup key carries effort.
        # v1.8.10a (RC10a item 3): the same key and value stated as a
        # threshold ("below 0.8") vs a point ("0.8") are DIFFERENT
        # assertions too — the dedup key carries the qualifier, so a
        # ceiling and a point never collapse into one claim.
        # RC11 (run-28 gap 2): the same key and value in Reasoning
        # vs Instant mode are DIFFERENT measurements too — the dedup
        # key carries the mode, so 73.28 (Reasoning) and 63.62
        # (Instant) never collapse into one claim.
        # RC11 contract fix (R30-01): the same context-window key
        # and value in different facets are DIFFERENT assertions —
        # a stated supported maximum and a shipped configuration
        # are related properties, not one claim restated — so the
        # dedup key carries the facet too.
        dedup   = (key, numeric, variant, subject, era, effort, endpoint, qualifier, mode, facet)
        if dedup in seen:
            idx = seen[dedup]
            if claims[idx].get("shot_count") is None and shot_count is not None:
                claims[idx]["shot_count"] = shot_count
            # v1.8.10 (RC10, run-25 gap 5): the fraction pass runs after
            # the inline pass, so a fraction claim (with a denominator)
            # meets an already-minted numerator — keep the denominator.
            if claims[idx].get("denominator") in (None, "") and denominator:
                claims[idx]["denominator"] = denominator
            return
        seen[dedup] = len(claims)
        claims.append({
            "entity_key":    key,
            "entity_label":  label,
            "raw_value":     raw_val.strip(),
            "numeric_value": numeric,
            "unit":          unit,
            "version":       version,
            "shot_count":    shot_count,
            "variant":       variant,
            "subject":       subject,
            "era":           era,
            "effort":        effort,
            "denominator":   denominator,
            "endpoint":      endpoint,
            "qualifier":     qualifier,
            "mode":          mode,
            "facet":         facet,
            "context":       context[:120],
        })

    text = _without_metadata(text)
    # Pass 1 — colon-delimited data lines (higher precision)
    for m in _COLON_RE.finditer(text):
        label_fragment = m.group(1).strip()
        raw_val        = m.group(2).strip()
        entity = _normalize_entity_key(label_fragment)
        if entity is None:
            continue
        key, label, ematch = entity
        key, label = _windowed_index(key, label, text, m.start(1) + m.group(1).find(ematch.group()), m.end(2))
        # A bare number followed by a count word ("GPQA: 94 problems") is
        # a count, not an unspecified unit — without this, a count and a
        # percentage on the same entity read as one comparable series.
        # Count detection applies to bare numbers only: a percentage
        # followed by a count word ("12% on 206 tasks") is still a %.
        bare = _unit_of(raw_val) == ""
        count_after = bare and _count_after(text, m.end())
        subject = _mapped_subject(text, m.start(2))
        # v1.8.10a (RC10a items 1–3): a colon line can state a fraction
        # ("KingBench: 33.2 out of 60"), a bare endpoint ("GPQA
        # baseline: 47.6") or a threshold ("GPQA: below 0.8") — the
        # denominator, endpoint and qualifier are part of the claim's
        # identity, not decoration.
        _out_m = re.match(r"\s+out\s+of\s+(\d+(?:\.\d+)?)",
                          text[m.end(2):m.end(2) + 15])
        _add(key, label, raw_val, m.group(0),
             unit_override="count" if count_after else "",
             version=_benchmark_version(key, m.group(0)),
             shot_count=_shot_count_for_match(text, m, 2),
             variant=_benchmark_variant(key, ematch.group(0), label_fragment[ematch.end():]),
             subject=subject,
             denominator=_out_m.group(1) if _out_m else "",
             endpoint=_bare_endpoint(label_fragment),
             qualifier=_benchmark_qualifier(text, m.start(2)),
             mode=_mode_in_line(text, m.start(2)))

    # Pass 2 — inline patterns (catches prose and snapshot lines)
    for m in _INLINE_ENTITY_RE.finditer(text):
        entity_frag = m.group(1).strip()
        raw_val     = m.group(2).strip()
        if not raw_val or raw_val == ".":
            continue
        if _is_version_number(text, m.start(2)) or \
                _is_model_version_number(text, m.start(2), m.end(2)):
            # v1.8.7: the number after the entity is a version token
            # ("Humanity's Last Exam (with tools): Fable 5.2 74.2%" —
            # the 5.2 is Fable's version, not the benchmark's score).
            # Look for the real score later in the same line instead
            # of minting the version or losing the score.
            entity = _normalize_entity_key(entity_frag)
            if entity is None:
                continue
            key, label, ematch = entity
            frag = text[m.start():m.end()]
            between = frag[ematch.end():m.start(2) - m.start()]
            variant = _benchmark_variant(key, ematch.group(0), between)
            _rescan_inline_score(text, m, key, label, variant, _add)
            continue
        entity = _normalize_entity_key(entity_frag)
        if entity is None:
            continue
        key, label, ematch = entity
        # v1.8.10 (RC10, run-25 gap 4): a benchmark name used as a
        # descriptor of an earlier benchmark ("AIME25 math benchmark")
        # is not the benchmark — the word right after it is
        # "benchmark"/"test"/"evaluation" and another benchmark name
        # already sits earlier in the line. Without this the same
        # number mints twice, once under the real benchmark and once
        # under the descriptor ("math").
        if key in _BENCHMARK_KEYS:
            _after_ent = text[m.end(1):m.end(1) + 15]
            if re.match(r"\s+(?:benchmark|test|evaluation)\b", _after_ent, re.I):
                _line_start = text.rfind("\n", 0, m.start()) + 1
                if re.search(_BENCHMARK_NAMES_RE, text[_line_start:m.start(1)], re.I):
                    continue
        key, label = _windowed_index(key, label, text, m.start(), m.end(2))
        # Variant identity: first qualifier after the base name, in the
        # entity match text + the span up to the value. ("SWE-bench Pro
        # v2" matches only "SWE-bench" in the alternation, so the "Pro"
        # lives in the span — the search covers both.)
        frag = text[m.start():m.end()]
        between = frag[ematch.end():m.start(2) - m.start()]
        variant = _benchmark_variant(key, ematch.group(0), between)
        if key in _BENCHMARK_KEYS:
            # RC11 (run-28 gap 2): "BFCL v4 against 73.12%" — the
            # value after "against" is the compared-against model's
            # figure, not this benchmark's score. Skip it (no rescan:
            # the rival's figure is not ours to claim). "against all
            # odds" never trips it — the guard needs "against" at the
            # end of the span or a model token after it.
            _against_m = re.search(r"\bagainst\b", between, re.I)
            if _against_m and (re.search(r"\bagainst\s*$", between) or
                               _MODEL_TOKEN_RE.search(between[_against_m.end():])):
                continue
        if key in _BENCHMARK_KEYS and _is_setting_number(text, m.start(2)):
            # The number is a measurement setting, not a score — look
            # for the real score later in the same line instead of
            # minting the setting as a claim (v1.8.5, Nov 6: "MMMU Pro
            # (Standard 10)" must not mint a claim of 10).
            _rescan_inline_score(text, m, key, label, variant, _add)
            continue
        if key in _BENCHMARK_KEYS and _is_following_benchmark_score(text, m.end()):
            # The number is the score of a following benchmark — the
            # reverse pass mints it under its own name (v1.8.5, Nov 6:
            # "82.2% on SWE-bench Verified" is not GPQA's score).
            continue
        if key in _BENCHMARK_KEYS and _number_followed_by_benchmark(text, m.end()):
            # v1.8.9 (run-20 gap 6): "the 84.0% RiemannBench result"
            # — the number is the FOLLOWING benchmark's score; the
            # preceding entity must not claim it.
            continue
        if key in _BENCHMARK_KEYS:
            # v1.8.10 (RC10, run-25 gap 2): a range endpoint is not a
            # benchmark score. "GPQA-Diamond and MMLU-Pro, average
            # output length drops by 10-14%" used to mint "10" as a
            # GPQA score and pool it against 47.6/47.58 — the false
            # conflict. A value immediately followed by "-<digit>"
            # (a hyphen range, with or without a %) is a range's low
            # end, not a point score.
            _after_val = text[m.end(2):m.end(2) + 15]
            if re.match(r"\s*[-\u2013]\s*\d", _after_val):
                continue
        # v1.8.10 (RC10, run-25 gap 5): a benchmark "score" must
        # read as a score. "KingBench 4 (7th overall...)" minted 7.0
        # (a rank), "took 431 minutes" minted 431.0 (a duration),
        # "took 1,128 steps" minted 1128.0 (a count), "Score (out of
        # 60" minted 60.0 (a denominator). Skip the value when it is
        # an ordinal, is immediately followed by a duration/count
        # unit, or is preceded by "out of". "points" is deliberately
        # not in the unit list — a score stated in points is a score.
        if key in _BENCHMARK_KEYS:
            _after_num = text[m.end(2):m.end(2) + 15]
            _before_num = text[max(0, m.start(2) - 12):m.start(2)]
            if re.match(r"(?:th|st|nd|rd)\b", _after_num):
                continue
            if re.match(r"\s+(?:minutes?|hours?|seconds?|days?|weeks?|steps?|tokens?|parameters?|layers?|questions?|tasks?|examples?|runs?)\b",
                        _after_num, re.I):
                continue
            # RC11 (run-28 gap 2): a hyphen-duration modifier
            # ("(7-hour timeout)") is the same non-score as the
            # space form above — the 7 is a duration, not a score.
            # Rescan for the real score later in the line.
            if re.match(r"-\s*(?:minutes?|hours?|seconds?|days?|weeks?)\b",
                        _after_num, re.I):
                _rescan_inline_score(text, m, key, label, variant, _add)
                continue
            if re.search(r"\bout of\s*$", _before_num):
                continue
        # Same bare-number count rule as the colon pass (Sieve gap
        # 2026-11-03: inline counts had no unit and "compared" with %).
        bare = _unit_of(raw_val) == ""
        count_after = bare and _count_after(text, m.end())
        # v1.8.7: the score belongs to the model named just before it.
        subject = _mapped_subject(text, m.start(2))
        # v1.8.10 (RC10, run-25 gap 4): "from X to Y" pairs mint BOTH
        # endpoints under the same benchmark key ("AIME25 from 19.17
        # to 30.42", "GPQA-Diamond from 47.58 to 56.26") — the old
        # pass minted only the first value, so baseline pairs never
        # aligned. Only the word "to" counts; a hyphen range stays
        # out (see the range-endpoint skip above). The endpoints are
        # marked before/after so the compare partitions them into two
        # pairs (baseline vs improved) instead of one four-value group
        # whose spread reads as a conflict.
        _to_m = None
        if key in _BENCHMARK_KEYS:
            _to_m = re.match(r"\s+to\s+([+-]?\$?\d[\d,\.]*(?:%|\s*bps)?)",
                             text[m.end(2):m.end(2) + 20])
        # v1.8.10a (RC10a items 1–3): the number after "out of" is the
        # denominator, not a second claim ("scored 33.2 out of 60");
        # a bare "baseline"/"improved" adjective marks the endpoint;
        # a threshold word before the number is the qualifier. The
        # from-to endpoint wins over the adjective: "GPQA improved
        # from 47.6" is a before-endpoint, not an after-endpoint.
        _out_m = re.match(r"\s+out\s+of\s+(\d+(?:\.\d+)?)",
                          text[m.end(2):m.end(2) + 15])
        _add(key, label, raw_val, m.group(0),
             unit_override="count" if count_after else "",
             version=_benchmark_version(key, m.group(0)),
             shot_count=_shot_count_for_match(text, m, 2),
             variant=variant,
             subject=subject,
             denominator=_out_m.group(1) if _out_m else "",
             endpoint="before" if _to_m else _bare_endpoint(
                 text[max(0, m.start(2) - 30):m.start(2)]),
             qualifier=_benchmark_qualifier(text, m.start(2)),
             mode=_mode_in_line(text, m.start(2)))
        if _to_m:
            _add(key, label, _to_m.group(1), m.group(0),
                 unit_override="count" if count_after else "",
                 version=_benchmark_version(key, m.group(0)),
                 shot_count=_shot_count_for_match(text, m, 2),
                 variant=variant,
                 subject=subject,
                 endpoint="after",
                 mode=_mode_in_line(text, m.start(2)))

    # Pass 3 — benchmark-reverse: "61.3% on GPQA" (score precedes the name)
    for m in _BENCHMARK_REVERSE_RE.finditer(text):
        raw_val = m.group(1).strip()
        # v1.8.10 (RC10, run-25 gap 4): a relative delta is not a
        # score — "10% more training compute raised AIME25 from
        # 19.17..." used to mint aime:10.0, which then polluted the
        # whole AIME group. A "%" followed by more/less/fewer/greater
        # (a change, not a result) never mints here.
        if re.match(r"\s*(?:more|less|fewer|greater|higher|lower|faster|slower|cheaper)\b",
                    text[m.end(1):m.end(1) + 15], re.I):
            continue
        if _is_version_number(text, m.start(1)):
            continue
        if _number_in_benchmark_parens(text, m.start(1)):
            # v1.8.9 (run-20 gap 6): "RiemannBench (84.0%), and
            # HLE-Diamond" — the 84.0% is RiemannBench's parenthesized
            # score, not HLE's; the reverse pass must not claim it.
            continue
        # RC11 (run-28 gap 2): another number between this value and
        # the benchmark name means the value belongs to an earlier
        # clause — "73.12% for DeepSeek V4 Flash 0731, 80.33% on
        # IFBench" must not mint 73.12 as IFBench's score.
        if re.search(r"\d", text[m.end(1):m.start(2)]):
            continue
        entity = _normalize_entity_key(m.group(2).strip())
        if entity is None:
            continue
        key, label, ematch = entity
        subject = _mapped_subject(text, m.start(1))
        # v1.8.10a (RC10a items 1–3): bare endpoint adjectives and
        # threshold qualifiers apply here too — and so does the "out of"
        # denominator ("scored 33.2 out of 60 on KingBench 4" is minted
        # here, entity after the number).
        _out_m = re.match(r"\s+out\s+of\s+(\d+(?:\.\d+)?)",
                          text[m.end(1):m.end(1) + 15])
        _add(key, label, raw_val, m.group(0),
             version=_benchmark_version(key, m.group(0) + text[m.end():m.end() + 10]),
             shot_count=_shot_count_for_match(text, m, 1),
             variant=_benchmark_variant(key, ematch.group(0), "", text[m.end():m.end() + 20]),
             subject=subject,
             denominator=_out_m.group(1) if _out_m else "",
             endpoint=_bare_endpoint(text[max(0, m.start(1) - 30):m.start(1)]),
             qualifier=_benchmark_qualifier(text, m.start(1)),
             mode=_mode_in_line(text, m.start(1)))

    # Pass 3b — score fractions (v1.8.10, RC10 run-25 gap 5): "scored
    # 33.2/60 on KingBench 4" — the numerator is the score, the
    # denominator is recorded, never a claim of its own. Prose only:
    # table rows ("| KingBench 4 | 33.2 / 60 |") stay out, so a
    # partial-build figure in the same row cannot mint as a second
    # score on the key. A fraction mints only with a score verb just
    # before it or a benchmark name just after it, and only when the
    # benchmark name resolves to a known key.
    for m in _FRACTION_RE.finditer(text):
        _line_start = text.rfind("\n", 0, m.start()) + 1
        _line_end = text.find("\n", m.end())
        _line_end = len(text) if _line_end == -1 else _line_end
        _line = text[_line_start:_line_end]
        if _line.lstrip().startswith("|"):
            continue
        _before = text[max(0, m.start() - 30):m.start()]
        _after = text[m.end():m.end() + 40]
        if not (_FRACTION_SCORE_VERB_RE.search(_before)
                or re.search(r"\bon\s+(" + _BENCHMARK_NAMES_RE + r")\b", _after, re.I)):
            continue
        _ent = None
        _am = re.search(r"\bon\s+(" + _BENCHMARK_NAMES_RE + r")\b", _after, re.I)
        if _am:
            _ent = _normalize_entity_key(_am.group(1))
        if _ent is None:
            _ent = _normalize_entity_key(_before)
        if _ent is None:
            continue
        key, label, ematch = _ent
        if key not in _BENCHMARK_KEYS:
            continue
        subject = _mapped_subject(text, m.start(1))
        _add(key, label, m.group(1), _line,
             denominator=m.group(2),
             version=_benchmark_version(key, _line),
             subject=subject,
             # v1.8.10a (RC10a items 2–3): a fraction can also carry a
             # bare endpoint adjective or a threshold qualifier.
             endpoint=_bare_endpoint(text[max(0, m.start(1) - 30):m.start(1)]),
             qualifier=_benchmark_qualifier(text, m.start(1)),
             mode=_mode_in_line(text, m.start(1)))

    # Pass 4 — pricing rows: a $ amount is a pricing claim only when
    # pricing words sit within ~60 chars, so market prices never match.
    # The tier is decided by ownership, not mere nearest-word distance:
    # in a pricing row each $ amount owns the tier word that FOLLOWS it
    # ("$0.30 per million input tokens") or IMMEDIATELY PRECEDES it
    # ("Input: $0.30") — never a tier word that belongs to a
    # neighbouring price. The old nearest-word rule keyed "$1.00 per
    # million output tokens" as input, because the previous price's
    # "input" was 14 chars before it and its own "output" 18 chars
    # after it (v1.8.5, Nov 6). So: a tier word immediately before the
    # amount (nothing but space/colon between) wins; otherwise the
    # nearest tier word after the amount within the same sentence (up
    # to the next $). The minting check above stays whole-window: a
    # pricing word anywhere nearby means it is a price; only the tier
    # is direction-scoped.
    # v1.8.7 (Arch gate points 1–2): tier resolution is positional
    # first ("$8 and $40 per million input and output tokens" assigns
    # $8→input, $40→output; a "$A / $B" slash pair takes the
    # complementary tier of its first element), then backward-adjacent,
    # then forward, then clause-level (the nearest tier word after the
    # previous $ in the same clause — "cached tokens ... cost $0.20",
    # "batch ($4 / $20 ...)"). Fast-mode and batch prices are their
    # own tiers; a price carries an era (current vs prior — "down
    # from $10", "against $10 / $50 for Fable 5.1"); a price that
    # states no era is era "unknown" and partitions apart from stated
    # eras instead of standing in for one. A per-task price
    # carries its measured subject. A $ amount with no resolvable tier
    # mints as bare "pricing" and is never compared (fail-closed).
    pair_tiers = _pricing_pair_tiers(text)
    close_amounts = set()
    for paragraph in re.finditer(r"[^\n]+", text):
        body = paragraph.group()
        closes = list(_DEBUT_CLOSE.finditer(body))
        issuers = list(_LISTING_NAME.finditer(body))
        tickers = set(re.findall(r'\b(?:ticker|symbol|on (?:Nasdaq|NYSE) as)\s+["“]?([A-Z]{1,6})\b', body))
        if len(closes) != 1 or len(issuers) != 1 or len(tickers) != 1:
            continue
        if re.search(r"\b(?:if|forecast|expected|projected|denied|incorrectly|hypothetical|would|could)\b", body, re.I):
            continue
        close = closes[0]
        owner = issuers[0]
        if close.start() < owner.start(1):
            continue
        if close.group().lower().startswith("closed"):
            # Only bind the directly following stock/ticker clause to the issuer.
            bridge = re.sub(r"(?<=\d)\.(?=\d)", "_", body[owner.end():close.start()])
            if not re.fullmatch(r'[^.!?]{0,90}\.\s+The stock(?:,? (?:trading under the |with )ticker ["“]?[A-Z]{1,6}(?:,?["”])?,?)? ', bridge):
                continue
        issuer = owner.group(1)
        ticker = next(iter(tickers))
        close_amounts.add(paragraph.start() + close.start(1))
        _add(f"share-close|{issuer.casefold()}|{ticker}|ipo-day-one", f"{issuer} ({ticker}) first-session close",
             close.group(1), close.group(), unit_override="$/share")
    # IPO offer price (v1.8.10, RC10 run-23 gap 3): the offer price is
    # minted the same way as the close, minus the ticker — the offer
    # sentence's paragraph names the issuer but the ticker lives in a
    # later paragraph, so the key is issuer-scoped, not ticker-scoped.
    # Same discipline otherwise: exactly one offer in the paragraph,
    # no forecast/conditional words, issuer stripped of a leading
    # sentence starter ("Today Anthropic" -> "Anthropic").
    offer_amounts = set()
    for paragraph in re.finditer(r"[^\n]+", text):
        body = paragraph.group()
        offers = list(_DEBUT_OFFER.finditer(body))
        if len(offers) != 1:
            continue
        if re.search(r"\b(?:if|forecast|expected|projected|denied|incorrectly|hypothetical|would|could)\b", body, re.I):
            continue
        offer = offers[0]
        issuer = offer.group(1).strip()
        while issuer.split(" ", 1)[0].lower().rstrip(",.") in _DEBUT_OFFER_STARTERS and " " in issuer:
            issuer = issuer.split(" ", 1)[1]
        if not issuer or issuer.lower() in ("unknown",):
            continue
        offer_amounts.add(paragraph.start() + offer.start(2))
        _add(f"share-offer|{issuer.casefold()}|ipo-day-one", f"{issuer} IPO offer price",
             offer.group(2), offer.group(0), unit_override="$/share")
    prev_amount: Dict = {}  # the previous $ amount's tier/era, for slash pairs
    for m in _DOLLAR_RE.finditer(text):
        if m.start(1) in close_amounts or m.start(1) in offer_amounts:
            continue
        window_start = max(0, m.start() - 60)
        window = text[window_start:m.end() + 60]
        # RC11 (run-29 gap A4): a bare $ in a price-table row past the
        # first two rows carries no pricing word within ±60 chars
        # ("Liquid AI d1.2-ultra, 74.8, US$133, 218 ms.") — the gate
        # would drop the whole row. A $ on the line immediately after
        # a tiered $ passes the gate on the table's authority; the
        # tier inheritance below (same line rule) then gives it the
        # table's tier. A $ anywhere else still needs a pricing word.
        if not _PRICING_WORDS_RE.search(window):
            cur_line = text.count("\n", 0, m.start())
            if not (prev_amount.get("tier")
                    and prev_amount.get("line") == cur_line - 1):
                continue
        dollar_pos = m.start() - window_start
        # The amount itself ends after its digits (and any decimal
        # point): sentence/forward scans start there, not at the $
        # sign — the "." in "$0.30" is a decimal point, not a
        # sentence break.
        amount_end = dollar_pos + len(m.group(0))
        seg_end = len(window)
        next_dollar = window.find("$", amount_end)
        if next_dollar != -1:
            seg_end = next_dollar
        for ch in (".", "!", "?", "\n"):
            p = window.find(ch, amount_end, seg_end)
            if p != -1:
                seg_end = min(seg_end, p)
        # The sentence containing this amount, for era / subject /
        # fast-mode / clause-level tier checks.
        sent_start = max(text.rfind("\n", 0, m.start()),
                         text.rfind(". ", 0, m.start())) + 1
        sent_end = len(text)
        for sep in ("\n", ". "):
            p = text.find(sep, m.end())
            if p != -1:
                sent_end = min(sent_end, p)
        sentence = text[sent_start:sent_end]
        amount_off = m.start(1) - sent_start
        # Tier ownership (v1.8.5 + v1.8.7): positional pair first,
        # then backward-adjacent, then forward, then clause-level.
        # A slash pair ("$4 / $20") takes the complementary tier of
        # its first element when the first element resolved a tier.
        tier = pair_tiers.get(m.start(1), "")
        if not tier:
            between_prev = ""
            if prev_amount and prev_amount.get("end") is not None:
                between_prev = text[prev_amount["end"]:m.start()]
            if prev_amount.get("tier") and re.fullmatch(r"\s*/\s*", between_prev or ""):
                prev_tier = prev_amount["tier"]
                tier = {
                    "input": "output", "output": "input",
                    "fast-input": "fast-output", "fast-output": "fast-input",
                    "batch-input": "batch-output", "batch-output": "batch-input",
                    "cached": "cached", "per-task": "per-task",
                }.get(prev_tier, "")
        if not tier:
            # v1.8.8 r2: a "·"-separated price list ("[$4 in · $0.2
            # cached · $20 out / 1M]") — each amount takes the tier
            # word in its own segment, including the "in"/"out"
            # abbreviations the full-word regexes never see.
            tier = _dot_list_tier(text, m.start())
        if not tier:
            back_seg = window[max(0, dollar_pos - 16):dollar_pos]
            back = _BACKWARD_TIER_RE.search(back_seg)
            # v1.8.8 r2: a tier word that directly trails a $ amount
            # belongs to that amount, not this one ("$0.2 cached $20"
            # must not give $20 the cached tier).
            if back and not _tier_word_is_speed(back_seg, back.end()) \
                    and not _tier_word_trails_amount(back_seg[:back.start()]):
                raw_tier = back.group(1).lower()
                if raw_tier in ("cache", "cached"):
                    tier = "cached"
                elif raw_tier.replace(" ", "-") in ("per-task",):
                    tier = "per-task"
                elif raw_tier in ("input", "output", "batch"):
                    # "Cached input: $0.10" — a cached/cache word
                    # immediately before the tier word qualifies it:
                    # the price is a cached price, not a standard one.
                    # Without this the nearest tier word wins and the
                    # cached price conflates with the standard input
                    # price of the same model.
                    if raw_tier in ("input", "output") and re.search(
                            r"\b(?:cached|cache)\s+$", back_seg[:back.start()], re.I):
                        tier = "cached"
                    else:
                        tier = raw_tier
                # "fast" alone is not a tier — it only qualifies
                # input/output, which the fast-mode check below handles.
        if not tier:
            nearest_dist = None
            for word_re, word_key in ((_INPUT_WORD_RE, "input"), (_OUTPUT_WORD_RE, "output"),
                                      (_CACHED_WORD_RE, "cached"), (_CACHE_WORD_RE, "cached"),
                                      (_BATCH_WORD_RE, "batch"), (_FAST_WORD_RE, "fast"),
                                      (_PER_TASK_RE, "per-task")):
                for wm in word_re.finditer(window, amount_end, seg_end):
                    if _tier_word_is_speed(window, wm.end()):
                        continue
                    # A tier word that directly introduces the NEXT
                    # price ("batch ($4 ...") belongs to that price,
                    # not this one — skip it when only whitespace/an
                    # open paren sits between it and the next $.
                    if seg_end < len(window) and window[seg_end:seg_end + 1] == "$" \
                            and re.fullmatch(r"\s*\(\s*", window[wm.end():seg_end]):
                        continue
                    dist = wm.start() - dollar_pos
                    if dist <= 30 and (nearest_dist is None or dist < nearest_dist):
                        tier, nearest_dist = word_key, dist
        if not tier:
            # Clause-level: the nearest tier word after the previous $
            # in the same clause ("cached tokens ... cost $0.20",
            # "batch ($4 / $20 ...)"). A tier word that belongs to a
            # previous price (separated by another $) never counts.
            # The previous $ is the one before THIS amount's own $
            # (at amount_off - 1) — rfind up to amount_off would find
            # the amount's own $ and leave an empty clause.
            own_dollar = m.start() - sent_start
            prev_dollar = sentence.rfind("$", 0, own_dollar)
            clause_start = prev_dollar + 1 if prev_dollar != -1 else 0
            clause_before = sentence[clause_start:amount_off]
            best_pos, best_tier = -1, ""
            for word_re, word_key in ((_INPUT_WORD_RE, "input"), (_OUTPUT_WORD_RE, "output"),
                                      (_CACHED_WORD_RE, "cached"), (_CACHE_WORD_RE, "cached"),
                                      (_BATCH_WORD_RE, "batch"), (_PER_TASK_RE, "per-task")):
                for wm in word_re.finditer(clause_before):
                    if _tier_word_is_speed(clause_before, wm.end()):
                        continue
                    # v1.8.8 r2: a tier word that directly trails a $
                    # amount belongs to that amount, not this one —
                    # but ONLY across a "·" list separator ("$0.2
                    # cached · $20" — the "cached" is $0.2's). In a
                    # comma/and series ("$7.76 per task ..., $6.59 at
                    # medium") the tier word IS the series' tier for
                    # the later amounts, which carry none of their own.
                    abs_pos = clause_start + wm.start()
                    if _tier_word_trails_amount(
                            sentence[max(0, abs_pos - 20):abs_pos]) \
                            and "·" in clause_before[wm.end():]:
                        continue
                    if wm.start() > best_pos:
                        best_pos, best_tier = wm.start(), word_key
            if best_tier:
                # Same cached qualifier as the backward branch: a
                # cached/cache word immediately before the winning
                # tier word makes it a cached price ("cached tokens
                # ... cost $0.20" is a cached price, not an input one).
                if best_tier in ("input", "output") and re.search(
                        r"\b(?:cached|cache)\s+$", clause_before[:best_pos], re.I):
                    tier = "cached"
                else:
                    tier = best_tier
        if not tier:
            # "Against"-pair inheritance: the second element of an
            # "X against Y" pair takes the first element's tier when
            # the pair names one price list ("cache reads ($0.20
            # against $0.25)" — both are cache-read prices; "cached
            # tokens ... cost $0.20 per million against $1.00 for
            # Astra" — the $1.00 is Astra's cached-token price, so
            # it inherits the cached tier too, and the "for Astra"
            # names its SUBJECT, not a different tier). Worker B
            # (v1.8.9 correction): the old check required the text
            # between the two amounts to be exactly "against", so a
            # unit phrase ("per million against") broke the
            # inheritance and the second price minted as bare
            # pricing — an unmatched claim. Any short gap carrying
            # "against"/"vs" and no other $ now inherits.
            if prev_amount.get("tier") and prev_amount.get("end") is not None:
                between_prev = text[prev_amount["end"]:m.start()]
                if len(between_prev) <= 40 and "$" not in between_prev \
                        and "\n" not in between_prev \
                        and re.search(r"\b(?:against|vs\.?)\b", between_prev):
                    tier = prev_amount["tier"]
        if not tier:
            # RC11 (run-29 gap A4): table-row tier inheritance — a
            # bare $ in a price-table row ("Base Labs Bison 31B,
            # 75.9, US$345, 154 ms.") takes the tier of the previous
            # row's $ when that $ is on the immediately preceding
            # line, this line carries no tier word of its own, and
            # this $ is the first $ on its line. The row's model
            # names its subject (below), so the inherited tier never
            # merges models — the $345 stays Bison's, the $133 stays
            # d1.3-ultra's. A prose $ ("against medians of US$137")
            # never inherits: its previous line carries no $.
            cur_line = text.count("\n", 0, m.start())
            if prev_amount.get("tier") and prev_amount.get("line") == cur_line - 1:
                line_start = text.rfind("\n", 0, m.start()) + 1
                line_end = text.find("\n", m.end())
                line = text[line_start:line_end if line_end != -1 else len(text)]
                if "$" not in text[line_start:m.start()] and not any(
                        wr.search(line) for wr in
                        (_INPUT_WORD_RE, _OUTPUT_WORD_RE, _CACHED_WORD_RE,
                         _CACHE_WORD_RE, _BATCH_WORD_RE, _PER_TASK_RE)):
                    tier = prev_amount["tier"]
        if not tier:
            # Sentence-level per-task: a "$X" introduced by "for" in
            # a sentence that names a per-task price elsewhere ("61.82
            # for $9.08 per task, against 59.11 for $10.04 ... (48.21
            # for $2.45 against 56.41 for $3.80)") is itself a
            # per-task price — the tier word belongs to the sentence's
            # comparison, not only to the first amount's clause.
            own_dollar = m.start() - sent_start
            before_amt = sentence[max(0, own_dollar - 6):own_dollar]
            if re.search(r"\bfor\s*$", before_amt) and _PER_TASK_RE.search(sentence):
                tier = "per-task"
        # Fast mode qualifies an input/output tier; a fast-mode price
        # with no input/output word is unresolvable (bare, never compared).
        is_fast = bool(_FAST_MODE_RE.search(sentence))
        if tier in ("input", "output") and is_fast:
            tier = "fast-" + tier
        elif tier == "batch":
            # A bare batch amount is the first of a batch pair (or a
            # lone batch price): batch-input. Its slash partner takes
            # the complement (batch-output) via the pair rule above.
            tier = "batch-input"
        era = _pricing_era(sentence, amount_off)
        # A slash-pair complement inherits the first element's era.
        if prev_amount.get("tier") and re.fullmatch(r"\s*/\s*", text[prev_amount.get("end", m.start()):m.start()] or ""):
            era = prev_amount.get("era", era)
        subject = ""
        if _pricing_is_against_second_side(sentence, amount_off):
            # Worker B (v1.8.9 correction): a second-side price
            # belongs to the compared-against model — the against
            # rule runs FIRST, before the nearest-model rule can
            # claim it for the first side's model (Medium's prior
            # $10/$50 "against $10 / $50 for Claude Fable 5.1" read
            # as Fable 5.2's; the $4/$20 "against" Opus 5.5's
            # would read as Fable 5.2's the same way).
            subject = _pricing_against_subject(sentence, amount_off)
        elif tier == "per-task":
            subject = _pricing_subject(sentence, amount_off)
        else:
            # v1.8.9 (run-20 gap 3): standard tiers partition by
            # subject too — the partition already is (era, subject),
            # it was just always "" for standard tiers. Worker B:
            # a bare "pricing" claim also takes its subject here
            # ("GPT-6 Astra costs $10 and $50 on standard tasks" —
            # Astra's prices, tier-less but owned, so they stand as
            # Astra uniques instead of unmatched abstentions).
            # text[:m.start()] is passed so a bare family name can
            # resolve against the versioned model named earlier in
            # the document when the sentence itself was truncated
            # at an abbreviation ("Nov. 9, ...").
            subject = _pricing_standard_subject(
                sentence, amount_off, text[:m.start()])
        # Thinking level, per-task prices only: a standard-tier price
        # does not vary by thinking level, so it never carries one.
        effort = _pricing_effort(sentence, amount_off) if tier == "per-task" else ""
        if not subject:
            # A standard-tier price on the second side of an "against"
            # comparison naming a different model belongs to that
            # model ("$8 / $40 against $4 / $20" for Opus 5.5) — it
            # must not compare against the first model's prices.
            subject = _pricing_against_subject(sentence, amount_off)
        if subject == "mythos-5-2":
            # Worker B (v1.8.9 correction): Fable 5.2 and Mythos 5.2
            # are the same underlying model at the same $8/$40 price
            # (the primary says so, and lists the same price for
            # both) — a Mythos 5.2 price IS the Fable 5.2 price for
            # comparison, so it canonicalizes to fable-5-2 and the
            # primary's $8/$40 join the other docs' $8/$40 group
            # instead of partitioning under mythos-5-1 (the baseline
            # the old nearest-model rule read). Mythos 5.1 is a
            # different generation and never canonicalizes.
            subject = "fable-5-2"
        if tier == "input":
            key, label = "pricing-input", "Pricing (input)"
        elif tier == "output":
            key, label = "pricing-output", "Pricing (output)"
        elif tier == "cached":
            key, label = "pricing-cached", "Pricing (cached)"
        elif tier == "per-task":
            key, label = "pricing-per-task", "Pricing (per task)"
        elif tier == "fast-input":
            key, label = "pricing-fast-input", "Pricing (fast input)"
        elif tier == "fast-output":
            key, label = "pricing-fast-output", "Pricing (fast output)"
        elif tier == "batch-input":
            key, label = "pricing-batch-input", "Pricing (batch input)"
        elif tier == "batch-output":
            key, label = "pricing-batch-output", "Pricing (batch output)"
        else:
            key, label = "pricing", "Pricing"
        _add(key, label, m.group(1), window.strip()[:120], unit_override="$",
             subject=subject, era=era, effort=effort)
        # RC11 (run-29 gap A4): record the line index so the next
        # row of a price table can inherit this amount's tier.
        prev_amount = {"tier": tier, "era": era, "end": m.end(),
                       "line": text.count("\n", 0, m.start())}

    # Pass 5 — benchmark table rows (v1.8.7, Arch gate point 1): a
    # list-item row names a benchmark and then a run of model scores.
    # Mapped benchmarks mint mapped claims (subject = the model);
    # unmapped benchmarks are handled by the generic fallback's
    # table-row pass in extract_generic_quantitative_claims.
    # RC11 contract fix (R28-07): a grid row's first cell is also
    # minted by Pass 1 with subject "" (no model token sits before
    # the number in the line). The grid entry knows the column
    # model — upgrade that claim's subject instead of minting a
    # second claim for the same figure, mirroring the generic
    # table-row pass's upgrade scan. An already-upgraded claim is
    # skipped, so a value repeated for two models mints fresh for
    # the second (RC10b item 7).
    _upgraded_mapped_ids = set()
    for row in _parse_table_rows(text):
        if not row["benchmark_key"]:
            continue
        key = row["benchmark_key"]
        label = _normalize_entity_key(row["benchmark_name"])
        display = label[1] if label else row["benchmark_name"]
        _upgraded = False
        for _c in claims:
            if id(_c) in _upgraded_mapped_ids:
                continue
            if (_c["entity_key"] == key
                    and _c["numeric_value"] == float(row["value"])
                    and not _c.get("subject")
                    and _c.get("context")
                    and _c["context"] in row["line"]):
                _c["subject"] = row["model_slug"]
                _upgraded_mapped_ids.add(id(_c))
                _upgraded = True
                break
        if _upgraded:
            continue
        _add(key, display, row["raw"], row["line"][:120],
             version=row["version"], variant=row["variant"],
             subject=row["model_slug"],
             mode=_mode_in_line(row["line"],
                                max(0, row["line"].find(row["raw"]))))

    # Pass 6 — context window (RC11, run-30 gap A1): see
    # _CONTEXT_WINDOW_RES above. The subject is the model token (or
    # smaller-variant designation) in the line; a line with no model
    # token mints subject "" — the primary's 1M and OrcaRouter's
    # 262,144 then meet in one partition. They do NOT conflict:
    # each claim carries its facet (RC11 contract fix, R30-01) —
    # "configured" for the shipped max_position_embeddings,
    # "supported_max" for the stated maximum — and the comparator
    # diverts a mixed-facet group to clarification as related
    # properties. A GigaChat 3.5 vs GigaChat 4 row is skipped by
    # the vs rule and never pools. The raw surface ("1M",
    # "262,144") is kept as raw_value with the normalized count
    # passed as numeric_value, so the generic pass's (sentence,
    # value) dedup still sees the original text and never
    # double-mints the figure as tokens.
    _cw_pos = 0
    for _cw_idx, _cw_line in enumerate(text.split("\n")):
        _cw_start = _cw_pos
        _cw_pos += len(_cw_line) + 1
        # A feed file's first line is its headline ("Sber Releases
        # GigaChat 4 With 1M-Token Window...") — a headline about a
        # window is not a window statement, and its "1M-Token Window"
        # would otherwise mint a false 1,000,000. The skip applies
        # ONLY to the "N-token window" headline pattern
        # (_CONTEXT_WINDOW_RES[2]): a first-line data statement
        # ("max_position_embeddings to 262,144", a "| Context window
        # | 1M tokens |" table row) still mints.
        if _cw_idx == 0:
            _cw_res = _CONTEXT_WINDOW_RES[:2]
        else:
            _cw_res = _CONTEXT_WINDOW_RES
        if _cw_line.lstrip().startswith("#"):
            continue
        if _CONTEXT_WINDOW_VS_RE.search(_cw_line):
            continue
        for _cw_rx in _cw_res:
            for _cw_m in _cw_rx.finditer(_cw_line):
                _cw_val = _context_window_value(_cw_m.group(1))
                if _cw_val is None:
                    continue
                _cw_num = _cw_start + _cw_m.start(1)
                _cw_subj = _mapped_subject(text, _cw_num)
                if not _cw_subj:
                    # The line's own model, named at its start
                    # ("LingSante-3.1-air-VL has ... Its model card
                    # lists a 256,000-token context window") — the
                    # nearest model token in the line before the
                    # number. Without it the air-VL window pools
                    # under subject "" with the flash's 1M/262,144.
                    _cw_before = text[max(_cw_start, _cw_num - 300):_cw_num]
                    _cw_best = ""
                    for _cw_tok in _MODEL_TOKEN_RE.finditer(_cw_before):
                        _cw_best = _cw_tok.group(1)
                    if _cw_best:
                        _cw_subj = _model_slug(_cw_best)
                _add("context-window", "Context window", _cw_m.group(1),
                     _cw_line[:120], unit_override="tokens",
                     subject=_cw_subj, numeric_value=_cw_val,
                     facet=("configured" if _cw_rx is _CONTEXT_WINDOW_RES[0]
                            else "supported_max"))

    if dropped_out is not None:
        dropped_out.extend(dropped)

    return claims


# ── Generic quantitative-claim fallback (v1.8.6, P2) ──────────────────────
# Benchmark/pricing extraction only covers mapped entities. Vendor
# announcements and release notes repeat figures — benchmark scores,
# counts, percentages, costs — that no mapped entity catches, so compare
# used to report zero shared claims on documents that agree everywhere
# (Nov 7 GPT-6 Cyber packet, Nov 8 ADK 2.14.0 packet: 0 shared, 0
# conflicts, 0 aligned, on docs agreeing on every figure). The fallback
# extracts bounded generic quantitative claims from ordinary sentences
# and compares only compatible identities: same metric family, same
# measured subject (when stated), same context numbers (denominator),
# same unit. It never expands the benchmark map, and it never calls
# repetition "independent verification" — shared entries carry their
# attribution, and a single-originator figure says so on the entry.
#
# Bounds, by design:
#   - a number needs a metric cue (a verb or count noun naming what it
#     measures) — metric-less numbers are skipped, never guessed;
#   - versions, years, times, hyphenated modifiers (30-node, 200-turn),
#     multipliers ("five times"), error codes and URLs are not claims;
#   - number words only for three–nineteen, tens and hyphenated
#     compounds, only next to a count noun (one/two excluded);
#   - currency forces family "cost" (or "grants" when the clause names
#     a grant); a per-unit denominator separates totals from per-unit
#     figures ($1,279 per LPE exploit is not $1,213,430 total);
#   - the measured subject is the nearest product token in the claim's
#     own segment (since the previous number / until the next one), so
#     "99.93% ... compared to 94.49% for GPT-5.6 Cyber" does not pin
#     the 99.93% on GPT-5.6;
#   - the benchmark name is recorded on the claim but is NOT part of
#     the identity: a benchmark named in one doc and unnamed in another
#     ("RemoteExploitBench" in the TSN 95% sentence, unnamed in the
#     primary's) is the same claim. Two different NAMED benchmarks in
#     one group is a benchmark mismatch instead (see compare_documents).
_GENERIC_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
# Rejoin a month abbreviation only before a day on the same line.
_MONTH_ABBR_END_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$", re.I)
_MONTH_ABBR_DAY_START_RE = re.compile(r"(?:0?[1-9]|[12]\d|3[01])(?!\w|\.\d)")


def _generic_split_sentences(text: str) -> List[str]:
    """Preserve abbreviated dates without merging ordinary sentence/line breaks."""
    out: List[str] = []
    for line in text.splitlines():
        line_parts: List[str] = []
        for part in _GENERIC_SENT_SPLIT_RE.split(line):
            part = part.strip()
            if not part:
                continue
            if (line_parts and _MONTH_ABBR_END_RE.search(line_parts[-1])
                    and _MONTH_ABBR_DAY_START_RE.match(part)):
                line_parts[-1] += " " + part
            else:
                line_parts.append(part)
        out.extend(line_parts)
    return out

# v1.8.8 r2: a feed-header label line ("Source: ...", "Published:
# ...", "Fetched: ...", "URL: ...") is a label, not a sentence — the
# InfoWorld header's "62%" minted as a bench=infoworld claim (run-17
# gap 8). Only the label prefix is skipped; a body sentence that
# happens to contain "Source:" mid-sentence is untouched.
# v1.8.10 (RC10, run-24 gap 1): the "# Source N — ..." feed form
# and the bare PRIMARY:/SECONDARY:/TERTIARY: label form are feed
# headers too — the numeric and generic passes must not read numbers
# out of them (the "# Source 1" in a run-24 header is not a claim).
_GENERIC_FEED_HEADER_LINE_RE = re.compile(
    r"^(?:Source|Published|Fetched|URL|Author|Length|Coverage)\s*:"
    r"|^#\s*Source\s*\d+\s*[—\-]"
    r"|^(?:PRIMARY|SECONDARY|TERTIARY|COVERAGE)\s*[—\-:]", re.I)
_GENERIC_CLAUSE_SPLIT_RE = re.compile(r"[,;]|\s+and\s+")
_GENERIC_DIGIT_RE = re.compile(
    # One greedy digit run (commas allowed, must END on a digit):
    # "2026" must match whole — the old \d{1,3} alternative split it
    # into "202" + "6" and minted two spurious claims, and a trailing
    # comma ("July 2026,") must not join the match or the year guard
    # fails. "1,724", "2.8", "48.5", "0.30" all match. "trillion"
    # joins million/billion/thousand as a magnitude suffix (v1.8.7:
    # "$2 trillion" is $2,000,000,000,000, not $2).
    # Gaps build 2026-12-06 (G10, Dec 5/6 runs): the WORD form
    # "percent" / "per cent" is a percent suffix too — "3 percent
    # relative error" used to mint as a bare count 3.0 under metric
    # "score". The \b after "percent" keeps "percentage" out: "3
    # percentage points" is a percentage-point gap, not a plain
    # percent, and must keep its existing handling.
    r"([$£€]?)(\d(?:[\d,]*\d)?(?:\.\d+)?)"
    r"(\s*(?:%|percent\b|per\s+cent\b|million|billion|trillion|thousand))?"
)
_GENERIC_NUMBER_WORDS = {
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_GENERIC_NUMBER_WORD_RE = re.compile(
    r"\b((?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ]"
    r"(?:one|two|three|four|five|six|seven|eight|nine)"
    r"|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen"
    r"|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty"
    r"|forty|fifty|sixty|seventy|eighty|ninety)\b",
    re.I,
)
# Product tokens: an ALLCAPS-ish name, optionally versioned, optionally
# followed by a display word ("GPT-6 Cyber", "GPT-5.6 Sol", "GPT-6").
# CamelCase names (ExploitGym, OpenAI, RemoteExploitBench) are not
# product tokens — they are benchmarks or orgs, caught elsewhere.
_GENERIC_PRODUCT_RE = re.compile(
    r"\b([A-Z]{2,}(?:[-.][A-Za-z0-9]+)*(?:\s+(?:[A-Z][a-zA-Z]+|[A-Z]{2,})){0,2})\b"
)
_GENERIC_PRODUCT_BASE_STOPLIST = {
    "lpe", "api", "url", "cve", "http", "https", "html", "css", "sql",
    "json", "sdk", "gpu", "cpu", "ram", "tls", "ssl", "dns", "ai", "ml",
    "llm", "cli", "tbd", "faq", "pdf", "doc", "jpg", "png", "svg", "xml",
    "csv", "io", "os", "vm",
}
# Metric cues, in list order only as a tiebreak — the metric function
# picks by NEARNESS to the number, not by list position (a cue that
# belongs to another number in the same sentence must not win).
_GENERIC_METRIC_CUES = [
    (re.compile(r"\brecall\b", re.I), "recall"),
    (re.compile(r"percentage[- ]points?", re.I), "percentage-point gap"),
    (re.compile(r"relative improvement", re.I), "relative improvement"),
    (re.compile(r"\bfaster\b", re.I), "speed"),
    (re.compile(r"\bmemory\b", re.I), "memory"),
    (re.compile(r"\bsampl\w*\b", re.I), "samples"),
    (re.compile(r"out-of-scope", re.I), "out-of-scope avoidance"),
    (re.compile(r"refrain\w*\s+.{0,30}exploit|exploit\w*\s+.{0,30}refrain", re.I),
     "out-of-scope avoidance"),
    (re.compile(r"proofs? of concept|\bpocs?\b", re.I), "proofs of concept"),
    (re.compile(r"\btechniques?\b", re.I), "techniques"),
    (re.compile(r"disclos\w*", re.I), "findings disclosed"),
    (re.compile(r"reported\b.{0,60}\bto maintainers\b", re.I), "findings disclosed"),
    # "exploit" as a whole word only: "ExploitGym" must not fire it
    # (a benchmark name is not an exploit count — "48.5% on
    # ExploitGym" is a score), and "exploitation" as an adjective
    # ("10 new exploitation techniques") must not fire it either.
    (re.compile(r"\bexploit(?:s|ed|ing)?\b", re.I), "exploits"),
    (re.compile(r"\blpe\b", re.I), "exploits"),
    (re.compile(r"reproduc\w*", re.I), "vulnerabilities"),
    (re.compile(r"\bpatch\w*\b|\bstaging\b", re.I), "patches"),
    (re.compile(r"\bmodules?\b", re.I), "modules"),
    (re.compile(r"\btoolsets?\b|\bintegrations?\b", re.I), "features"),
    (re.compile(r"\bfeatures?\b", re.I), "features"),
    (re.compile(r"\bcomponents?\b", re.I), "components"),
    (re.compile(r"breaking changes?", re.I), "breaking changes"),
    (re.compile(r"vulnerabilit\w*", re.I), "vulnerabilities"),
    # v1.8.7: "1,829 CVEs" is a vulnerability count, not a score —
    # the CVE token right after the number names the family.
    (re.compile(r"\bCVEs?\b", re.I), "vulnerabilities"),
    (re.compile(r"\bflaws?\b|\bissues?\b", re.I), "vulnerabilities"),
    (re.compile(r"\bfindings?\b", re.I), "findings"),
    (re.compile(r"\brefus\w*\b", re.I), "refusal"),
    (re.compile(r"\bcomplet\w*\b", re.I), "completion"),
    # Gaps build 2026-12-06 (G6a, Dec 6 run 37): "reaches" is the
    # present tense of "reached" — the paper's "fine-tuning Crashtral
    # reaches 3% relative error" minted nothing because only the past
    # tense was a cue, while "achieves" already covers both tenses
    # via \w*. "accurate" joins the same cue: "2.7 percent more
    # accurate" is an accuracy claim, and accuracy language is score
    # language. (The >= 1e6 guard below still keeps billion-scale
    # magnitudes from reading as scores.)
    (re.compile(r"\bscores?\b|\bscored\b|\bachiev\w*\b|\breach\w*\b|\baccurat\w*\b", re.I), "score"),
    # Subject-attribution build 2026-12-08 (Arch's brief): a word
    # error rate is its own family, distinct from a generic score —
    # a WER 4.39 and a generic score 4.39 for the same owner are
    # different claims and must not share a key. (Dec 8 build keyed
    # both as "score".) The bare "WER" is uppercase-only so lowercase
    # prose never fires it.
    (re.compile(r"\bword error rates?\b", re.I), "word error rate"),
    (re.compile(r"\bWER\b"), "word error rate"),
    # Gaps build 2026-12-10 (run-40 gap 2): an Elo rating is a score
    # ("1,072 Elo for Nano Banana 3") — without a cue the thousands
    # separator parses fine but the figure never mints at all.
    # Case-sensitive: lowercase "elo" is not the rating.
    (re.compile(r"\bElo\b"), "score"),
    # v1.8.7: "mean rewards", "performance", "graded criteria" name a
    # score just as "score" does — a bare decimal under one of these
    # cues is a measurement, not a task count.
    (re.compile(r"\brewards?\b", re.I), "score"),
    (re.compile(r"\bperformance\b", re.I), "score"),
    (re.compile(r"\bcriteria\b", re.I), "score"),
    # v1.8.7: count-noun families for the run 10/11 headline figures
    # ("41 of 57 facts", "20,000 tokens per question", "55% fewer
    # blocks", "1,000 agents", "128 dreaming sessions").
    (re.compile(r"\bfacts?\b", re.I), "facts"),
    (re.compile(r"\btokens?\b", re.I), "tokens"),
    (re.compile(r"\bblocks?\b", re.I), "blocks"),
    (re.compile(r"\bsubagents?\b|\bagents?\b", re.I), "agents"),
    (re.compile(r"\bsessions?\b", re.I), "sessions"),
    # Gaps build 2026-12-10 (run-41 gap 2): headline count nouns —
    # "100 million seats", "over 200 models", "300+ connectors",
    # "1 billion people using our Gemini app". "people" reads as
    # users: a count of people using a product is a user count.
    (re.compile(r"\bseats?\b", re.I), "seats"),
    (re.compile(r"\bmodels?\b", re.I), "models"),
    (re.compile(r"\bconnectors?\b", re.I), "connectors"),
    (re.compile(r"\busers?\b|\bpeople\b", re.I), "users"),
    (re.compile(r"\bretention\b", re.I), "retention"),
    # "48.5% on ExploitGym": a number followed by "on <Benchmark>" is
    # a score on that benchmark. RC11 (run-30 gap 2): the name may be
    # all-caps ("on BFCL", "on GPQA") or hyphenated ("on
    # HLE-with-tools", "on Terminal-Bench") — the CamelCase-only form
    # missed those, so 72.22 benched to the NEXT number's benchmark.
    (re.compile(r"\bon\s+(?:[A-Z][a-z]+(?:[A-Z][a-z]+)+|[A-Z]{3,}(?:-[A-Za-z0-9]+)*|[A-Z][A-Za-z]*(?:-[A-Z][A-Za-z]*)+)\b"), "score"),
    # RC11 (run-30 gap 2): a lowercase "figure" names a score
    # ("HealthBench Professional — 65.72, the highest figure in that
    # row"). Singular and lowercase only, so "Figure 3" labels and
    # "figures show 20 models" never fire it — and never possessive
    # ("The figure's alt text" is a chart, not a number).
    (re.compile(r"\bfigure(?!'s)\b"), "score"),
    # RC11 (run-27 gap 1): latency is a measurement ("reduces chassis
    # control latency by 78%", "whole-vehicle latency down about
    # 50%") — without a cue those percentages never mint at all.
    (re.compile(r"\blatenc(?:y|ies)\b", re.I), "latency"),
    (re.compile(r"\btasks?\b", re.I), "tasks"),
    (re.compile(r"\btargets?\b", re.I), "targets"),
    (re.compile(r"\bgrants?\b", re.I), "grants"),
    (re.compile(r"\bcandidates?\b", re.I), "candidates"),
    (re.compile(r"lines? of code|code ?base", re.I), "code"),
    (re.compile(r"\bcost\b|\bcredits?\b", re.I), "cost"),
    # v1.8.10 (RC10, run-25 gap 6): scale families. "750B parameters",
    # "28 layers", "128K context" are the model's size, not a score \u2014
    # without a family they never mint at all (Dealroom coverage 0.0).
    (re.compile(r"\bparameters?\b|\bparams?\b", re.I), "parameters"),
    (re.compile(r"\blayers?\b", re.I), "layers"),
    (re.compile(r"\bcontext(?:\s+window)?\b", re.I), "context"),
    # v1.8.10 (RC10, run-24): perplexity. "MAI-2 Base at 0.819
    # log-perplexity", "GPT-3.5 at ~0.99 log-perplexity" \u2014 a bare
    # decimal under a perplexity cue is a measurement. NOT a
    # count-noun family (its values ARE bare decimals).
    (re.compile(r"\b(?:log[-\s]?)?perplexity\b|\blog[-\s]?loss\b|\bcross-entropy loss\b", re.I), "perplexity"),
]
_GENERIC_FAMILY_LABELS = {
    "score": "score", "recall": "recall", "speed": "workflow speed",
    "memory": "peak memory", "modules": "modules", "features": "features",
    "components": "components", "breaking changes": "breaking changes",
    "exploits": "exploits", "vulnerabilities": "vulnerabilities",
    "findings": "findings", "findings disclosed": "critical findings disclosed",
    "patches": "patches", "refusal": "task refusal",
    "completion": "task completion",
    "out-of-scope avoidance": "out-of-scope avoidance rate",
    "relative improvement": "relative improvement",
    "percentage-point gap": "percentage-point gap",
    "cost": "cost", "grants": "grants", "candidates": "candidate findings",
    "targets": "audit targets", "techniques": "exploitation techniques",
    "proofs of concept": "proofs of concept", "tasks": "tasks",
    "code": "code base share", "samples": "sampled items",
    "facts": "facts", "tokens": "tokens", "blocks": "blocks",
    "agents": "agents", "sessions": "sessions", "retention": "retention",
    "size": "size", "duration": "duration",
    "parameters": "parameters", "layers": "layers", "context": "context",
    "perplexity": "perplexity",
    # Subject-attribution build 2026-12-08: word error rate is its
    # own family (see the metric cues); it labels as itself.
    "word error rate": "word error rate",
    # RC11 (run-27 gap 1): latency.
    "latency": "latency",
    # Gaps build 2026-12-10 (run-41 gap 2): headline count families.
    "seats": "seats", "models": "models", "connectors": "connectors",
    "users": "users", "share": "share", "resolution": "resolution",
}
# Count-noun families (v1.8.7): a non-integer bare decimal (0.838,
# 61.82) is a measurement, never a count of these — the decimal guard
# in _generic_metric excludes them for such numbers, so a version
# fragment or a score is never read as a task count.
_GENERIC_COUNT_NOUN_FAMILIES = {
    "tasks", "findings", "components", "modules", "features",
    "techniques", "proofs of concept", "samples", "exploits",
    "vulnerabilities", "patches", "grants", "candidates", "targets",
    "facts", "tokens", "blocks", "agents", "sessions", "breaking changes",
    "code", "parameters", "layers", "context",
    # Gaps build 2026-12-10 (run-41 gap 2): headline count families —
    # a bare decimal never takes them (the decimal guard in
    # _generic_metric skips count-noun families for non-integers).
    "seats", "models", "connectors", "users", "resolution",
    # Gaps build 2026-12-06 (G9b): "simulations" is a count-noun
    # family — a bare decimal never takes it (the decimal guard in
    # _generic_metric skips count-noun families for non-integers), and
    # the explicit immediate-noun rule above owns the minting.
    "simulations",
}
# Gaps build 2026-12-10 (Fix 1): the languages a word error rate
# can be measured in. A WER is always on a language — an English
# 5.22% and an Arabic 19.96% are different claims even when they
# share a benchmark and an owner. The list is the major languages
# an ASR leaderboard names; a sentence naming two distinct ones is
# ambiguous and leaves the marker off (the marker computation
# collapses Mandarin/Cantonese over Chinese first).
_GENERIC_LANGUAGE_RE = re.compile(
    r"\b(english|arabic|spanish|french|german|italian|portuguese|"
    r"dutch|russian|polish|ukrainian|turkish|japanese|chinese|"
    r"mandarin|cantonese|korean|hindi|bengali|vietnamese|thai|"
    r"indonesian|malay|swedish|norwegian|danish|finnish|greek|"
    r"hebrew|persian|urdu|punjabi|tamil|telugu|marathi|gujarati|"
    r"romanian|czech|hungarian|serbian|croatian|slovak|slovenian|"
    r"estonian|latvian|lithuanian|bulgarian|albanian|armenian|"
    r"georgian|kazakh|uzbek|mongolian|nepali|khmer|lao|burmese|"
    r"amharic|swahili|yoruba|igbo|hausa|zulu|xhosa|afrikaans|"
    r"icelandic|irish|welsh|basque|catalan|galician)\b", re.I)
# A month-day date ("April 7", "November 6", "Nov. 9") is a date, never
# a claim value (v1.8.7: the 7 in "April 7" must never become a
# critical-findings count, and the 6 in "November 6" never a component
# count).
_GENERIC_MONTH_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|"
    r"Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)\s*$", re.I)
_GENERIC_MONTH_AFTER_RE = re.compile(
    r"^\s*(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|"
    r"Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)\b", re.I)
# A duration mints only under a completion verb (v1.8.7): "took 30
# hours", "completed ... in 18 hours", "took 11 days" are durations;
# "within 12 hours", "after 10 days", "for eight days" stay skipped.
_GENERIC_COMPLETION_VERB_RE = re.compile(
    r"\b(?:took|completed?|finished|spent|lasted|formalized?|formalised?|built|solved|proved|achieved)\b|\bin just\b", re.I)
_GENERIC_SIZE_UNIT_RE = re.compile(r"\s*(KB|MB|GB|TB)\b", re.I)
_GENERIC_CTX_NUM_RE = re.compile(
    # Denominators only: node/turn/run/test/task/workflow/user. Day and
    # hour are durations, not denominators ("within 12 hours" is not a
    # claim context — the ledger lists durations as not extracted).
    r"(\d+(?:\.\d+)?)[- ](node|turn|run|test|task|workflow|user)s?\b",
    re.I,
)
_GENERIC_DENOM_RE = re.compile(
    # At most two words after per/of — a longer capture swallows the
    # rest of the clause (\"per LPE exploit by OpenAI's arithmetic\")
    # and splits one denominator into two different keys.
    r"\b(?:per|out of|of)\s+([A-Za-z][\w\-]{0,20}(?:\s+[A-Za-z][\w\-]{0,20})?)"
)
# Gaps build 2026-12-06 (G5): first words of a hedge/qualifier phrase
# ("roughly", "about", "more than", "up to", ...) are never a
# denominator noun — "of roughly" is not a denominator.
_DENOM_HEDGE_WORDS = frozenset({
    "about", "approximately", "around", "roughly", "nearly", "almost",
    "up", "more", "over", "at", "just", "below", "under", "less",
    "fewer", "no", "above",
})
_GENERIC_QUALIFIER_RE = re.compile(
    r"\b(about|approximately|around|roughly|nearly|almost|up to|more than"
    r"|over|at least|just over|just under"
    # v1.8.10 (RC10, run-24 gap 2): threshold words. "Below 0.8" used
    # to capture NO qualifier, so a threshold read as a point value
    # and aligned with one. "below/under/less than/fewer than/at
    # most/no more than" are ceilings; "above" is a floor.
    r"|below|under|less than|fewer than|at most|no more than|above)\b|~",
    re.I,
)
# Threshold qualifiers (ceilings + floors): a value stated as a bound
# is not the same assertion as a point value, even inside tolerance.
_GENERIC_THRESHOLD_QUALS = {
    "below", "under", "less than", "fewer than", "at most",
    "no more than", "up to", "above", "more than", "over", "at least",
}
_GENERIC_UPPER_BOUND_QUALS = {"up to", "at most", "no more than"}
_GENERIC_APPROX_QUALS = {"about", "approximately", "~", "roughly", "nearly", "around", "almost"}
# Ceiling vs floor split of the threshold qualifiers (v1.8.10a, RC10a
# item 7): a point is compatible with a ceiling only at or below the
# bound, and with a floor only at or above it.
_CEILING_QUALS = {"below", "under", "less than", "fewer than", "at most",
                  "no more than", "up to"}
_FLOOR_QUALS = {"above", "more than", "over", "at least"}
# Currency units that mark an explicitly-quoted price (v1.8.10a, RC10a
# item 4): _unit_of mints "$" for $ amounts (and /bbl, /oz); no other
# currency unit exists in this tree.
_LABEL_CURRENCY_UNITS = frozenset({"$"})
# Superlative labels that mark a "high"/"peak" value (v1.8.10, RC10;
# hoisted to module level in v1.8.10a so the verdict loop's
# superlative guard and the label-contradiction scan share one rule).
_SUPERLATIVE_LABEL_RE = re.compile(
    r"\b(?:intraday|day|session|all-time|record|52-week)\s+(?:high|peak)\b"
    r"|\bhigh\s+of\b|\bpeak\s+of\b", re.I)
# Day/session markers for temporal scoping (v1.8.10a, RC10a item 5):
# a weekday or a relative day named in the claim's span.
_SESSION_DAY_RE = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|today|yesterday)\b", re.I)


def _label_excess_tolerance(claim: Dict) -> float:
    """Tolerance for the label-contradiction check on one labelled value.

    v1.8.10a (RC10a item 4): an explicitly-quoted currency price carries
    NO tolerance — a close above a stated intraday high is a
    contradiction at any excess, not noise. Other values keep the
    group's tolerance (0.15 below 20, 2% at/above 20)."""
    v = abs(claim.get("numeric_value") or 0)
    if (claim.get("unit") or "") in _LABEL_CURRENCY_UNITS:
        return 0.0
    return 0.15 if v < 20 else v * 0.02


def _session_marker(span: str) -> str:
    """The day/session a span names ("monday", "today", ...), or "".

    v1.8.10a (RC10a item 5): the temporal identity of a price claim,
    read from its own span text. Unstated means indistinguishable,
    not a session of its own."""
    m = _SESSION_DAY_RE.search(span or "")
    return m.group(1).lower() if m else ""


def _superlative_label_in_span(span: str, raw: str, value) -> Optional[str]:
    """The superlative label ("intraday high", "peak of", ...) attached
    to a value, read from the ~40 chars before the value in the claim's
    own span — so a span naming two values attributes each label to
    its own value. None when the value carries no superlative label."""
    if not span:
        return None
    pos = span.rfind(str(raw) if raw else str(value))
    if pos == -1:
        pos = span.rfind(str(value))
    if pos == -1:
        return None
    _m = _SUPERLATIVE_LABEL_RE.search(span[max(0, pos - 40):pos])
    return _m.group(0) if _m else None


_MODE_RE = re.compile(r"\b(Reasoning|Instant)\s+mode\b", re.I)


def _mode_in_line(text: str, num_start: int) -> str:
    """The evaluation mode for a number in its own sentence, or "".

    RC11 (run-28 gap 2): GigaChat 4 reports every benchmark in two
    modes — the Reasoning table and the "Instant mode:" line — and
    the two figures for one benchmark (FCL v4 73.28 vs 63.62,
    SWE-bench Verified 80.89 vs 80.82) are different measurements,
    not a disagreement. Only Instant is recorded: Reasoning is the
    default mode, so an unstated mode and a stated Reasoning mode
    are the same partition, while an explicitly Instant figure
    partitions apart. The mode word is the nearest "Reasoning mode"
    / "Instant mode" in the number's own SENTENCE (either direction,
    by character distance); a line-leading "Instant mode:" governs
    the whole line, which is one sentence. Sentence scope matters:
    a long paragraph can hold both modes ("...in Reasoning mode
    and 60.47% in Instant mode... Its reported Reasoning results
    also include 80.89%...") — the 80.89 belongs to its own
    sentence, not to the Instant figure two sentences back.
    "Reasoning and Instant modes" in a general statement does not
    match (the plural falls outside the pattern)."""
    line_start = text.rfind("\n", 0, num_start) + 1
    line_end = text.find("\n", num_start)
    line_end = len(text) if line_end == -1 else line_end
    # Sentence bounds inside the line: a boundary is [.!?] + space +
    # uppercase, or a newline (decimals like "80.89" never qualify —
    # the char after is a digit or lowercase). A semicolon is NOT a
    # boundary: a mode list is semicolon-separated ("Instant mode:
    # SWE-bench Verified 80.82 vs 39.70; ...; FCL v4 63.62 vs 51.57")
    # and the mode word governs the whole list.
    sent_start = line_start
    for m in re.finditer(r"[.!?]\s+(?=[A-Z])", text[line_start:num_start]):
        sent_start = line_start + m.end()
    sent_end = line_end
    for m in re.finditer(r"[.!?](?=\s+[A-Z])", text[num_start:line_end]):
        sent_end = num_start + m.start()
        break
    sentence = text[sent_start:sent_end]
    pos = num_start - sent_start
    best = ""
    best_dist = None
    for m in _MODE_RE.finditer(sentence):
        dist = abs(m.start() - pos)
        if best_dist is None or dist < best_dist:
            best, best_dist = m.group(1).lower(), dist
    return "instant" if best == "instant" else ""


def _benchmark_qualifier(text: str, num_start: int) -> str:
    """The qualifier nearest before a benchmark score ("below", "up to",
    "~"), from the ~30 chars before the number — the same rule the
    generic path applies via _generic_qualifier, but scoped to the
    current sentence so a qualifier from a previous sentence cannot
    leak onto this number. v1.8.10a (RC10a item 3): benchmark-key
    claims used to mint qualifier null, so "below 0.8" read as a point
    value and aligned with one."""
    window = text[max(0, num_start - 30):num_start]
    cut = max(window.rfind("."), window.rfind("!"),
              window.rfind("?"), window.rfind("\n"))
    if cut != -1:
        window = window[cut + 1:]
    # v1.8.10b-first-party-rc10c (item 1): the same qualifier
    # attachment rules as the generic path — a qualifier that
    # governs another number, or an "over" that is temporal, must
    # not become this claim's threshold qualifier.
    return _qualifier_from_window(window, text, num_start)


def _bare_endpoint(before_text: str) -> str:
    """Endpoint implied by a bare adjective before a benchmark score.

    v1.8.10a (RC10a item 2): "the baseline GPQA score was 47.6" is a
    before-endpoint; "the improved GPQA score was 47.6" is an
    after-endpoint. A bare score with neither adjective stays
    unmarked — it is neither endpoint, so guessing would be a
    fabrication (same rule as the from-to partition)."""
    if re.search(r"\bbaseline\b", before_text, re.I):
        return "before"
    if re.search(r"\bimproved\b", before_text, re.I):
        return "after"
    return ""


def _generic_fromto_endpoint(sentence: str, num_start: int, num_end: int) -> str:
    """Endpoint of a number in a from-to pair ("from X to Y").

    v1.8.10b-first-party-rc10c (item 1): the generic pass mints
    from-to endpoints the way the benchmark inline pass does — the
    from-value is "before", the to-value is "after" — so a pair is a
    trajectory, never two point claims that conflict. Two shapes:
    adjacent ("0.330 to 0.364", "from 47.6 to 56.3") and gapped
    ("from 0.330 at baseline to 0.641", where words sit between the
    from-value and "to"). A hyphen range ("10-14%") never reaches
    here — the hyphen skip in _generic_numbers_in drops it first.
    A number that is neither endpoint stays unmarked (""). The
    gapped shapes check the span for a sentence boundary (". " / "!"
    / "?" / newline) so a "from" in an earlier sentence never claims
    this number — a decimal point ("0.330") is not a boundary."""
    # After-endpoint first: this number completes a pair ("<digit> to
    # <this>" adjacent, or "from <digit> ... to <this>" in the clause).
    _before = sentence[max(0, num_start - 60):num_start]
    if re.search(r"\d\s+to\s*$", _before):
        return "after"
    _froms = list(re.finditer(r"\bfrom\b", _before))
    if _froms:
        _span = _before[_froms[-1].start():]
        if re.search(r"\bto\s*$", _span) \
                and not re.search(r"[.!?]\s|\n", _span):
            return "after"
    # Before-endpoint: this number opens a pair ("<this> to <digit>"
    # adjacent, or "from <this> ... to <digit>" in the clause).
    _after = sentence[num_end:num_end + 60]
    if re.match(r"\s+to\s+\d", _after):
        return "before"
    _before_from = sentence[max(0, num_start - 12):num_start]
    if re.search(r"\bfrom\b\s*$", _before_from):
        _tm = re.search(r"\bto\s+\d", _after)
        if _tm and not re.search(r"[.!?]\s|\n", _after[:_tm.start()]):
            return "before"
    return ""


def _superlative_excess(entries: List[Dict]) -> Optional[Tuple[Dict, Dict]]:
    """A superlative-labelled claim exceeded by another claim in the
    same group, or None.

    v1.8.10a (RC10a item 4): the verdict-loop half of the
    label-contradiction check. The excess must clear the labelled
    claim's tolerance (zero for an explicitly-quoted currency price —
    see _label_excess_tolerance), and the two claims' sessions must
    not distinguish them: the same session marker, or unstated on
    either side, means one session's high against its own close; two
    different stated sessions may both be correct, and those stay out
    of this guard (label_contradictions scopes them as candidates)."""
    for _e in entries:
        _c = _e["claim"]
        _v = _c.get("numeric_value")
        if _v is None:
            continue
        _span = _c.get("span", "") or _c.get("context", "")
        if _superlative_label_in_span(_span, _c.get("raw_value", ""), _v) is None:
            continue
        _tol = _label_excess_tolerance(_c)
        _sess = _session_marker(_span)
        for _o in entries:
            if _o is _e:
                continue
            _ov = _o["claim"].get("numeric_value")
            if _ov is None or _ov - _v <= _tol:
                continue
            _osess = _session_marker(_o["claim"].get("span", "")
                                     or _o["claim"].get("context", ""))
            if _sess and _osess and _sess != _osess:
                continue
            return (_e, _o)
    return None
# Verb-driven families: on a near-tie the governing verb names the
# count ("sampled 166 exploits" is a sample count). Derived families
# never hand their metric down to a baseline (a percentage-point gap
# is not the metric of the score it measures).
_GENERIC_VERB_DRIVEN_FAMILIES = {"samples", "findings disclosed"}
_GENERIC_DERIVED_FAMILIES = {"percentage-point gap", "relative improvement"}
_GENERIC_COMPARISON_MARKER_RE = re.compile(
    r"\bcompared (?:with|to)\b|\bversus\b|\bvs\.?\b|\bup from\b|\bdown from\b"
    r"|\bhigher than\b|\blower than\b|\bagainst\b|\bsplit\s+as\b",
    re.I,
)
_GENERIC_PRODUCTION_VERB_RE = re.compile(
    r"\b(?:produced|developed|found|identified|generated|created|reported"
    r"|disclosed|scored|achieved|reached|built|ran|conducted)\b",
    re.I,
)
_GENERIC_CAMEL_RE = re.compile(r"[A-Z][a-z]+(?:[A-Z][a-z]+)+")
_GENERIC_BENCH_ORG_STOPLIST = {
    "securityweek", "github", "gitlab", "huggingface", "coderabbit",
    "openai", "google", "microsoft", "mozilla", "meta", "amazon",
    "anthropic", "deepmind", "mistral", "cisco", "teamsrunner",
    "multirunconfig", "toolargsmatcher",
    # RC11 (run-28 gap 2): model/lab names, not benchmarks — without
    # them "for DeepSeek" attaches a score to bench=deepseek and
    # "GigaChat" reads as a benchmark, pooling unrelated scores.
    "deepseek", "gigachat",
    # Gaps build 2026-12-10 (Fix 1, second half): ElevenLabs is a
    # vendor/model name, not a benchmark — without it the run-39
    # primary's "with a WER of 5.22%" minted as an ElevenLabs score
    # (the harness rule counted one bench slug before the number),
    # so the 5.22% WER alignment never formed even after the
    # lang/setting split. Same precedent as DeepSeek/GigaChat.
    "elevenlabs",
    # v1.8.8 r2: a qualifier, not a benchmark ("SWE-bench Verified",
    # "OSWorld-Verified") — left in the named set it defeats the
    # exactly-one rule and blocks the real benchmark attaching.
    "verified",
}
_GENERIC_ASSERT_RE = re.compile(
    r"\b([A-Z][A-Za-z]{2,})\s+(?:says|said|claims|claimed|reports|reported"
    r"|states|stated|announced|confirmed)\b"
)
_GENERIC_ACCORDING_RE = re.compile(r"according to\s+([A-Z][A-Za-z]{2,})")
_GENERIC_HEADER_ORG_RE = re.compile(
    r"^(?:PRIMARY SOURCE|PRIMARY COMPANION|SECONDARY(?: SOURCE)?|TERTIARY(?: SOURCE)?|COVERAGE)\s*[—\-–]\s*([A-Z][A-Za-z0-9_-]{1,30}(?: +[A-Z][a-z][A-Za-z0-9_-]{0,29}){0,3})"
)
_GENERIC_FIRST_PERSON_RE = re.compile(
    r"\b(?:we|our)\b\s+(?:are|'re|built|conducted|used|found|developed"
    r"|introduced|disclosed|tested|ran|report|reports|also|spent|sampled"
    r"|identified|also)\b"
    r"|\bOur\s+(?:researchers|prototype|system|model|team)\b"
)
_GENERIC_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _generic_number_word_value(text: str) -> Optional[int]:
    parts = text.lower().replace("-", " ").split()
    if len(parts) == 1:
        return _GENERIC_NUMBER_WORDS.get(parts[0])
    if len(parts) == 2:
        tens = _GENERIC_NUMBER_WORDS.get(parts[0])
        ones = _GENERIC_NUMBER_WORDS.get(parts[1])
        if tens is not None and ones is not None and tens >= 20 and ones < 10:
            return tens + ones
    return None


# Not name tokens for the bare-integer version guard in
# _generic_is_version (RC11 maintenance, Dec 3, 2026; R32 gap 10):
# function words, months, weekdays, ordinals and quantity words
# that commonly precede a genuine count ("The 4 models",
# "December 1", "First 4", "Total 4 models").
_GENERIC_VERSION_NAME_STOPLIST = frozenset({
    # articles / determiners / pronouns
    "The", "A", "An", "This", "That", "These", "Those", "Each", "Every",
    "All", "No", "Any", "Some", "Both", "Either", "Neither", "It", "Its",
    "He", "She", "They", "We", "You", "His", "Her", "Their", "Our",
    "Your", "My", "Who", "What", "Which", "Whose",
    # prepositions / conjunctions / adverbs
    "In", "On", "At", "Of", "To", "For", "With", "By", "From", "After",
    "Before", "During", "Over", "Under", "Per", "Via", "Among", "Between",
    "Through", "Against", "Without", "Within", "Upon", "Across", "Around",
    "Behind", "Below", "Beyond", "Into", "Onto", "Toward", "Towards",
    "Until", "Since", "And", "Or", "But", "If", "When", "While", "As",
    "Than", "Then", "So", "Yet", "However", "Also", "Just", "Only",
    "Even", "Still", "Already", "Now", "Today", "Yesterday", "Tomorrow",
    # copula / auxiliaries
    "Is", "Was", "Are", "Were", "Be", "Been", "Being", "Has", "Have",
    "Had", "Do", "Does", "Did", "Will", "Would", "Can", "Could", "May",
    "Might", "Must", "Shall", "Should",
    # ordinals
    "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh",
    "Eighth", "Ninth", "Tenth", "Last", "Next", "Previous", "Final",
    # number words
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
    "Nine", "Ten",
    # months / weekdays
    "January", "February", "March", "April", "June", "July", "August",
    "September", "October", "November", "December",
    "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept",
    "Oct", "Nov", "Dec",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    "Sunday", "Mon", "Tue", "Tues", "Wed", "Thu", "Thur", "Thurs",
    "Fri", "Sat", "Sun",
    # quantity words that precede a genuine count
    "Total", "Overall", "Combined", "Average", "Mean", "Median", "Sum",
    "Count", "Number", "Amount",
    # numbered-thing nouns (RC11 maintenance, Dec 3, 2026 — the Nov 9
    # packet regression: "Figure 3" minted a 3.0 claim the suites pin,
    # and the bare-integer guard ate it). "Noun N" here names the Nth
    # item — a figure, a step, a task, a track — not a versioned
    # product, so the number still mints. Document structure, process
    # and time divisions, categories, and their abbreviations
    # ("Fig.", "No.", "Vol.", "Ch.", "Sec." — the lookup strips a
    # trailing dot, so the base form covers the abbreviation).
    "Figure", "Fig", "Table", "Chart", "Graph", "Diagram", "Plot",
    "Map", "Image", "Photo", "Clip", "Video", "Track", "Song",
    "Album", "Section", "Sec", "Chapter", "Ch", "Part", "Pt",
    "Step", "Phase", "Stage", "Level", "Round", "Trial", "Test",
    "Run", "Attempt", "Turn", "Pass", "Cycle", "Loop", "Wave",
    "Item", "Example", "Case", "Edition", "Volume", "Vol", "Issue",
    "Page", "Line", "Row", "Column", "Note", "Lesson", "Unit",
    "Module", "Episode", "Scene", "Act", "Appendix", "Exhibit",
    "Day", "Week", "Year", "Hour", "Minute", "Second", "Session",
    "Task", "Question", "Problem", "Prompt", "Query", "Sample",
    "Entry", "Record", "Field", "Slot", "Window", "Bucket", "Group",
    "Set", "Class", "Kind", "Type", "Form", "Sort", "Eq",
})


# Capitalized reporting/counting verbs that take a numeric object
# (RC11 maintenance repair, Dec 4, 2026 — the R34 "Lists 80" defect:
# "27B Card Lists 80 GB GPU Memory" lost a correctly-minted size
# 80.0 claim because "Lists" looked like a versioned name). A verb
# is not a product name, so "Lists 4 benchmarks" / "Scores 4 out
# of 5" still mint. Closed and deliberately narrow: only verbs that
# plausibly head a numeric object in headline/prose style. A verb
# outside this list ("Tallies 4 ...") is still eaten — see the
# residual-risk note on _generic_is_version.
_GENERIC_VERSION_VERB_STOPLIST = frozenset({
    "Lists", "List", "Scores", "Score", "Shows", "Show",
    "Reports", "Report", "Hits", "Hit", "Ranks", "Rank",
    "Rates", "Rate", "Counts", "Count", "Includes", "Include",
    "Contains", "Contain", "Covers", "Cover", "Offers", "Offer",
    "Provides", "Provide", "Features", "Feature", "Uses", "Use",
    "Runs", "Run", "Tests", "Test", "Measures", "Measure",
    "Records", "Record", "Reaches", "Reach", "Tops", "Top",
    "Beats", "Beat", "Gives", "Give", "Adds", "Add",
    "Claims", "Claim", "States", "State", "Notes", "Note",
})


# Units that can directly follow a bare integer measurement
# (RC11 maintenance repair, Dec 4, 2026 — the R34 "Lists 80 GB"
# defect, structural half of the fix). A version number is never
# followed directly by a physical/data unit, so "80 GB" is a
# measurement, not a version of whatever precedes it. Deliberately
# narrow: data units, frequencies, power/voltage, mass/length
# units, "%", and magnitude words. Single "m" is excluded (too
# ambiguous); a bare count followed by a plain noun ("4 models",
# "4 benchmarks") is NOT covered by this rule — that shape is
# handled by the verb stoplist above.
_GENERIC_FOLLOWING_UNIT_RE = re.compile(
    r"\s*(?:GB|MB|KB|TB|PB|EB|GHz|MHz|kHz|Hz|kW|W|V|kg|mg|mm|cm|km|"
    r"percent|million|billion|thousand)\b", re.I)


def _generic_is_version(sentence: str, start: int, end: int) -> bool:
    """True when a matched number is a version token, not a value.

    _is_version_number only catches a v/version prefix, which misses
    "Python 2.14.0" and "the version is 2.29.5". The fallback also
    treats a number followed by ".digit" as a version fragment, a
    number preceded by ".digit" as a version fragment, a dotted number
    right after a version-ish word ("ADK 2.14", "Python 2.14") as a
    version, and a number that is part of a model identifier
    ("GPT-6", "GPT-5.6" — a digit right after "-" or "." that follows
    a letter) as a version fragment. A dotted measurement ("48.5%",
    "2.8 million", "$0.30") is not a version: it carries a unit or a
    magnitude, and the word before it is not version-ish.
    """
    if _is_version_number(sentence, start):
        return True
    # v1.8.7: a model/benchmark version token ("Fable 5.2", "Opus
    # 5.5", "FrontierCode 2.0", "OSWorld 2.1", "CL-Bench 1.0") is an
    # identity, not a value — the version-ish word list above lacks
    # model/benchmark names, so delegate to the model-version check.
    if _is_model_version_number(sentence, start, end):
        return True
    # RC11 maintenance (Dec 3, 2026; R32 gap 10): a bare integer
    # directly after a capitalized name token is the name's version,
    # not a value — "Nemotron 4", "MolmoWeb 2", "Alpamayo 2 Edge".
    # The closed model-token list cannot know every new family, so
    # the shape itself decides. Function words (The/A/In/...),
    # months, weekdays, ordinals and quantity words are not names,
    # so "The 4 models", "December 1" and "First 4" still mint; a
    # multiplier ("4 times") is a value, not a version.
    # Repair (Dec 4, 2026; R34 "Lists 80" defect): two refinements,
    # both inside this branch only. (1) A capitalized reporting /
    # counting verb is not a name ("Lists 80 GB", "Lists 4
    # benchmarks", "Scores 4 out of 5" still mint) — see
    # _GENERIC_VERSION_VERB_STOPLIST. (2) A bare integer directly
    # followed by a measurement unit is a measurement, not a
    # version ("80 GB") — see _GENERIC_FOLLOWING_UNIT_RE. Neither
    # refinement touches the blocked shapes: "Zorblax 4 scored
    # ..." follows the integer with a verb, not a unit, and its
    # preceding token is a name, not a verb; "Quix 2, ..." follows
    # with a comma. Residual risk, stated honestly: a capitalized
    # verb outside the closed list ("Tallies 4 benchmarks") is
    # still eaten, and a versioned name that happens to be a listed
    # verb word would now mint — both are narrower than the defect
    # they replace, and the suites pin the known shapes.
    _raw = sentence[start:end].rstrip(",.")
    if _raw.isdigit():
        _mtok = re.search(r"([A-Za-z][A-Za-z0-9._-]*)\s*$", sentence[:start])
        if _mtok and not re.match(r"\s*(?:times|fold)\b", sentence[end:], re.I):
            _tok = _mtok.group(1).rstrip("-.")
            # A trailing dot is an abbreviation mark ("Fig.", "No."),
            # not part of the name — compare the base form.
            _tok = _tok.rstrip(".")
            if (len(_tok) >= 2 and any(ch.isupper() for ch in _tok)
                    and _tok not in _GENERIC_VERSION_NAME_STOPLIST
                    and _tok not in _GENERIC_VERSION_VERB_STOPLIST
                    and not sentence[end:].lstrip().startswith("%")
                    and not _GENERIC_FOLLOWING_UNIT_RE.match(sentence[end:])):
                return True
    if re.match(r"\.\d", sentence[end:]):
        return True
    if start >= 2 and sentence[start - 1] == "." and sentence[start - 2].isdigit():
        return True
    # Model identifier: a digit right after "-" or "." that follows a
    # letter ("GPT-6", "GPT-5.6", "v2.14" without the v caught above).
    if start >= 2 and sentence[start - 1] in "-." and sentence[start - 2].isalpha():
        return True
    if "." in sentence[start:end]:
        before = sentence[max(0, start - 12):start]
        if re.search(
                r"\b(?:python|release|version|v|build|sdk|api|adk|gpt|gemini"
                r"|claude|chrome|node|npm|pip|java|go|rust|app|os|ios|android"
                r"|linux|windows|macos)\s*$", before, re.I):
            return True
        # RC11 (run-27 gap 3): a dotted number directly after a
        # two-word capitalized product name is its version ("NOMI
        # Intelligence 4.0", "World Model 3.0") — unless the name is
        # a known benchmark ("Decision Index 76.4", "GPQA Diamond
        # 82.83" are scores, not versions).
        _before30 = sentence[max(0, start - 30):start]
        _tw = re.search(r"\b([A-Z][A-Za-z0-9]*\s+[A-Z][a-z]+)\s*$", _before30)
        if _tw:
            _name = _tw.group(1)
            if not _generic_benchmark_phrase(_name) and not _normalize_entity_key(_name):
                return True
    return False


_GENERIC_CTX_UNIT_RE = re.compile(
    r"[- ](?:node|turn|run|test|task|workflow|user)s?\b", re.I)
_GENERIC_DURATION_RE = re.compile(
    r"\s*(?:hours?|minutes?|seconds?|days?|weeks?|months?|years?)\b", re.I)


# RC11 (run-29 gap 3): count/measurement nouns that may follow a
# magnitude letter ("420M tokens", "2B parameters", "128K context").
# A bare size descriptor ("8B model", "560B Medical", "31B answers")
# is NOT a count — the model size in a name is not 31 billion of
# anything. "model" (singular) is deliberately absent: "8B model"
# is one model of size 8B. RC11 maintenance (Dec 3, 2026; R34):
# "27B dense models" is models OF size 27B, and "a 4B agent" is one
# agent of size 4B, not 27 billion models or 4 billion agents — but
# the plurals "models" and "agent"/"agents" stay IN the set: the
# Dec 4 B2 controls showed the global removal also kills genuine
# counts ("served 4B agents", "evaluated 2M models"). Size
# descriptors are suppressed by _generic_is_size_descriptor instead
# of by removing the nouns. A magnitude letter before a sized
# object names the size; only a countable unit (tokens,
# parameters, users, ...) names a count.
_GENERIC_MAGNITUDE_COUNT_NOUNS = {
    "token", "tokens", "parameter", "parameters", "param", "params",
    "user", "users", "person", "people", "question", "questions",
    "task", "tasks", "models", "example", "examples", "sample",
    "samples", "item", "items", "entry", "entries", "run", "runs",
    "agent", "agents", "system", "systems", "document", "documents",
    "record", "records", "file", "files", "line", "lines", "word",
    "words", "character", "characters", "byte", "bytes", "call",
    "calls", "request", "requests", "session", "sessions",
    "conversation", "conversations", "message", "messages", "image",
    "images", "output", "outputs", "video", "videos", "page", "pages", "search", "searches",
    "query", "queries", "device", "devices", "sensor", "sensors",
    "signal", "signals", "finding", "findings", "vulnerability",
    "vulnerabilities", "exploit", "exploits", "flag", "flags", "test",
    "tests", "benchmark", "benchmarks", "eval", "evals", "evaluation",
    "evaluations", "fact", "facts", "block", "blocks", "module",
    "modules", "component", "components", "feature", "features",
    "candidate", "candidates", "target", "targets", "context",
    "views", "downloads", "nodes", "prompts", "completions",
    # Gaps build 2026-12-06 (G9a): "simulation"/"simulations" is a
    # count noun for the magnitude-letter rule ("55k simulations",
    # "40k full-vehicle simulations").
    "simulation", "simulations",
}
# Gaps build 2026-12-10: the nouns a number can count, used by the
# count-noun guard in _generic_metric — the FIRST of these after a
# number is what that number counts, so a distant agents/models/
# seats/connectors/users cue must not claim it. The magnitude count
# nouns plus the few nouns a count noun can be mistaken for
# ("plugin", "technique") and the count-noun families themselves.
_GENERIC_COUNT_NOUN_SKIP_SET = _GENERIC_MAGNITUDE_COUNT_NOUNS | {
    "model", "plugin", "plugins", "technique", "techniques",
    "seat", "seats", "connector", "connectors",
    # Gaps build 2026-12-10 (run-39 follow-on): "14 languages" and
    # "six long-form English datasets" were minting as models claims
    # because the models cue sat earlier in the sentence and neither
    # "languages" nor "datasets" was in the set — the first count
    # noun after the number is what the number counts, so both
    # belong here. A number that counts models keeps its cue: the
    # guard stops at the FIRST count noun, and "models" is the
    # cue's own noun.
    "language", "languages", "dataset", "datasets",
}
# Modifiers that may sit between a magnitude letter and its count
# noun ("17B active parameters", "280B total parameters"), plus the
# "per" that joins a per-unit count ("8B activated per token").
_GENERIC_MAGNITUDE_MODIFIERS = {
    "total", "active", "activated", "trainable", "sparse", "dense",
}


def _generic_is_size_descriptor(sentence: str, num_start: int, noun: str) -> bool:
    """True when a magnitude + count-noun phrase names a size, not a
    count — RC11 maintenance (Dec 4, 2026), narrowing the B2 guard
    after Arch's positive-count controls.

    Only "agent"/"agents"/"models" are size-ambiguous: a magnitude
    before any other count noun ("2B parameters", "420M tokens") is
    always a count. Three constructions name a size:

    - Singular "agent": one item of that size, never a count of
      billions — "a 4B agent", "the 4B agent", "for a 4B agent".
      (Singular "model" is not in the count-noun set at all.)
    - A list of magnitudes before the noun: "Size: 4B, 9B and 27B
      dense models", "as 4B and 8B models" — the list enumerates
      sizes. A magnitude list is genuinely ambiguous with a
      multi-count reading ("served 2B and 4B agents") and is read
      as sizes; see the B2 controls report.
    - An explicit size label: "Size: 27B dense models".
    """
    if noun not in ("agent", "agents", "models"):
        return False
    if noun == "agent":
        return True
    before = sentence[:num_start]
    if re.search(r"(?:\d+\s*[BMKT]\s*(?:,\s*|\s+and\s+))+\s*$", before):
        return True
    if re.search(r"\bsize\s*:\s*(?:\d+\s*[BMKT]\s*(?:,\s*|and\s+)?)*$",
                 before, re.I):
        return True
    return False


def _generic_is_context_count(sentence: str, start: int, end: int) -> bool:
    """Exclude evaluation-set size and observation windows from generic metrics."""
    before, after = sentence[max(0, start - 35):start], sentence[end:]
    if re.match(r"-datasets?\b", after, re.I):
        return True
    if (re.search(r"\b(?:across|on|over|from)\s+(?:the\s+)?$", before, re.I)
            and re.match(r"\s+(?:(?:[\w-]+)\s+){0,3}(?:datasets?|test sets?)\b",
                         after, re.I)
            and re.search(r"\b(?:WER|word error rates?|scores?|scored|accuracy)\b", sentence, re.I)):
        return True
    return bool(re.search(r"\b(?:first|last)\s+$", before, re.I)
                and re.match(r"\s+(?:full\s+)?(?:days?|weeks?|months?|hours?)\b",
                             after, re.I))


def _generic_numbers_in(sentence: str, prev_sentence: str = "") -> List[Dict]:
    """Claim-candidate numbers in one sentence: digit numbers and
    number words, with positions, values, units and currency.

    Excluded (they are context, not claims): version tokens, bare
    years, times, hyphenated/attached modifiers (30-node, 200-turn,
    "200 turns" — recorded separately as context numbers), durations
    ("within 12 hours", "after 10 days" — the ledger lists durations
    as not extracted), multipliers ("five times"), numbers followed by
    a letter (570s, 5x — except a magnitude letter after currency,
    $5B), and numbers inside URLs.
    """
    numbers: List[Dict] = []
    for m in _GENERIC_DIGIT_RE.finditer(sentence):
        currency, digits, suffix = m.group(1), m.group(2), (m.group(3) or "").strip()
        start, end = m.start(), m.end()
        # RC11 (run-30 gap A1): the count noun the magnitude-letter
        # rule finds for this number ("" unless the rule fires) —
        # carried on the number dict so the caller can use it as the
        # family instead of a nearer cue.
        _magnitude_noun = ""
        if _generic_is_version(sentence, start, end):
            continue
        # v1.8.8 r2: a digit run glued to a preceding letter is part
        # of an identifier ("Work360", "Qwen3.8", "H100"), not a
        # claim value — the "360" in "Work360 benchmark score" is
        # the benchmark's name, and minting it manufactures a
        # task-count conflict (run-17 gap 3).
        if start > 0 and sentence[start - 1].isalpha():
            continue
        after = sentence[end:end + 1]
        before = sentence[start - 1:start] if start > 0 else ""
        # v1.8.10b (RC10b, run-26 gap 4): a digit immediately after "@"
        # is a rank specifier ("pass@1", "recall@5", "top@3"), not a
        # claim value — the "1" in "pass@1" is the k, and minting it
        # pooled it with the "six" of "six-hour" as an ExploitGym
        # task count.
        if before == "@":
            continue
        # RC11 (run-30 gap 3): a number assigned to a sampling
        # parameter ("temperature=1.0", "top_p=0.95", "top_k=20") is
        # a setting, not a measurement — skip numbers immediately
        # preceded by "=" (with or without surrounding spaces).
        if re.search(r"=\s*$", sentence[max(0, start - 3):start]):
            continue
        if after == "-" or after == ":" or before == ":":
            # v1.8.7: "30-day retention" is a retention claim, not a
            # hyphenated context modifier ("30-node", "200-turn") —
            # the hyphen skip does not fire for an N-day retention
            # phrase.
            if after == "-" and re.match(
                    r"-\s*days?\s+(?:data\s+)?retention\b",
                    sentence[end:end + 25], re.I):
                pass
            # v1.8.10 (RC10, run-25 gap 6): a hyphenated magnitude noun
            # ("750-billion-parameter", "1M-token") is a claim about the
            # model's size, not a hyphenated context modifier. The
            # magnitude word after the hyphen is applied to the value
            # below, at the suffix-multiplication step.
            elif after == "-" and re.match(
                    r"-\s*(?:billion|million|trillion|thousand)?\s*(?:tokens?|parameters?)\b",
                    sentence[end:end + 30], re.I):
                pass
            else:
                continue
        # Range endpoint ("lines 0-98"): a number right after "-" that
        # follows a digit is the second half of a range, not a claim.
        if start >= 2 and sentence[start - 1] == "-" and (sentence[start - 2].isdigit() or sentence[start - 2] in "BMKT"):
            continue
        # v1.8.10b-first-party-rc10c (item 1): the RC10 "X to Y" skip is
        # REMOVED. It dropped both endpoints of every from-to pair in
        # the generic pass ("GPQA improved from 47.6 to 56.3" minted
        # nothing; "Sonnet 4.6 barely moved (0.330 to 0.364)" minted
        # nothing), which silently dropped the Nov 9 128.0-sessions
        # group, the Nov 7 166.0-exploits group, and the F3 temporal
        # pair — all RC10 regressions (RC9 minted them). A from-to
        # endpoint is a claim, not a point value: the number loop
        # marks it before/after (see _generic_fromto_endpoint) so the
        # compare treats it as a trajectory endpoint, never as a bare
        # point. Only the hyphen range stays out (the rules above):
        # "10-14%" is a range, "from 19.2 to 30.4" is a change.
        # v1.8.8 r2: a slash-date fragment ("2026/11/15" — the 11 and
        # the 15; a bare "11/15") is a date, never a claim value, just
        # as a hyphen date fragment is not (the range rule above
        # covers "-"). The day guard needs two digits so a genuine
        # fraction ("3/4") keeps minting.
        if start >= 2 and sentence[start - 1] == "/" and sentence[start - 2].isdigit():
            continue
        if re.match(r"/\d{2}\b", sentence[end:]):
            continue
        # v1.8.10 (RC10, run-25 gap 5): a spaced fraction denominator
        # ("33.2 / 60") is not a claim — the 60 is the denominator
        # of the 33.2 score, not a KingBench score of 60. Only when
        # the numerator is a decimal (a score fraction); integer
        # fractions ("3/4") and dates keep their existing handling.
        if re.search(r"\d+\.\d+\s*/\s*$", sentence[max(0, start - 15):start]):
            continue
        # Attached context modifier ("30-node", "200 turns") or a
        # duration ("12 hours", "10 days") — context, not a claim.
        if _GENERIC_CTX_UNIT_RE.match(sentence[end:]):
            continue
        # v1.8.7: a duration mints only under a completion verb
        # ("took 30 hours", "completed ... in 18 hours", "took 11
        # days"); "within 12 hours", "after 10 days", "for eight
        # days" stay skipped.
        value = float(digits.replace(",", ""))
        dur_m = _GENERIC_DURATION_RE.match(sentence[end:])
        _inf_dur_m = None
        if not dur_m:
            # "41.8 inference minutes per task" — the duration unit
            # is "inference minutes", not bare "minutes".
            _inf_dur_m = re.match(
                r"\s+inference\s+(minutes?|hours?|seconds?)\b",
                sentence[end:], re.I)
        if dur_m or _inf_dur_m:
            dur_span = (dur_m.group(0) if dur_m
                        else _inf_dur_m.group(0))
            dur_unit = (dur_m.group(0).strip().lower() if dur_m
                        else _inf_dur_m.group(1).lower())
            # The completion verb may sit well before the duration in
            # a long sentence ("formalized Fermat's Last Theorem in
            # the Lean proof assistant in 30 hours") — check the whole
            # sentence before the number, not a 40-char window.
            before = sentence[:start]
            if not _GENERIC_COMPLETION_VERB_RE.search(before):
                # v1.8.9 (run-20 gap 11): a task duration in a model
                # table row ("Gemini 4 Neon Extra High: 61, $6.44 per
                # task, 21.5 minutes") carries no completion verb —
                # the "per task" + minutes + model-row context IS the
                # duration claim. Without it the minutes never mint
                # and no cross-unit speed check is possible. Only when
                # the sentence names a model token and a per-task
                # phrase, so "took 5 minutes" prose and "within 12
                # hours" context stay out.
                if not (re.search(r"\bper task\b", sentence, re.I)
                        and _MODEL_TOKEN_RE.search(sentence)):
                    continue
            numbers.append({
                "start": start, "end": end + len(dur_span),
                "value": value, "raw": sentence[start:end + len(dur_span)].strip(),
                "unit": dur_unit, "currency": currency,
                "duration": True,
            })
            continue
        # v1.8.7: a month-day date ("April 7", "November 6", "Nov. 9",
        # "7 April") is a date, never a claim value.
        if _GENERIC_MONTH_RE.search(sentence[max(0, start - 15):start]) or \
                _GENERIC_MONTH_AFTER_RE.match(sentence[end:end + 12]):
            continue
        # v1.8.7: a denominator number ("41 of 57 facts" — the 57; "41
        # of the 57 facts") is part of the numerator's denominator,
        # not a claim of its own. The numerator mints with the
        # denominator recorded; the denominator never mints.
        if re.search(r"\d+\s+of\s+(?:the\s+)?$", sentence[max(0, start - 20):start]):
            continue
        # v1.8.7: a question count in a sentence that also carries a
        # percentage is the set size, not a claim ("Across 25
        # evaluation questions, wiki-only performance increased from
        # 13% to 48%" — the 25 is the evaluation set; "On 24 merger
        # questions, Claude scored 87%..." — the 24 is the merger
        # set). Two different sets' sizes (24 vs 25) are not a
        # disagreement, and the percentages carry the claim.
        if not suffix and "%" in sentence:
            after_words = re.findall(r"[A-Za-z]+", sentence[end:end + 40])[:3]
            if "questions" in [w.lower() for w in after_words]:
                continue
        if not currency and not suffix and _generic_is_context_count(sentence, start, end):
            continue
        if re.search(r"https?://\S*$", sentence[:start]):
            continue
        if suffix == "%" or suffix.lower() in ("percent", "per cent"):
            unit = "percent"
        elif suffix:
            value *= {"million": 1e6, "billion": 1e9, "trillion": 1e12,
                      "thousand": 1e3}[suffix.lower()]
            unit = "count"
        elif not currency:
            # v1.8.10 (RC10, run-25 gap 6): hyphenated magnitude
            # ("750-billion-parameter") — the magnitude word sits
            # after the hyphen, not as a suffix, so apply it here.
            # This branch also owns the unit for the no-suffix,
            # no-currency case (it precedes the currency/else arms).
            _hm = re.match(r"-\s*(billion|million|trillion|thousand)\b", sentence[end:], re.I)
            if _hm:
                value *= {"million": 1e6, "billion": 1e9, "trillion": 1e12,
                          "thousand": 1e3}[_hm.group(1).lower()]
            unit = "count"
        elif currency:
            unit = currency
        else:
            unit = "count"
        if not currency and not suffix and re.fullmatch(r"\d{4}", digits) \
                and 1900 <= int(digits) <= 2099:
            continue
        # v1.8.7: a size unit ("283 KB", "25 KB") is a size claim, not
        # a bare count — it bypasses metric cues (family "size").
        size_m = _GENERIC_SIZE_UNIT_RE.match(sentence[end:])
        if size_m and not currency and not suffix:
            numbers.append({
                "start": start, "end": end + len(size_m.group(0)),
                "value": value, "raw": sentence[start:end + len(size_m.group(0))].strip(),
                "unit": size_m.group(1).upper(), "currency": currency,
                "size": True,
            })
            continue
        # v1.8.8 r2: a "%" terminates the number — a following word is
        # a qualifier ("67.7%with tools", "89.0%with tools"), not part
        # of the number. Without this the generic pass skips every
        # glued percentage the mapped pass does not already cover
        # (run-17 gap 4: Chartography 89.0%, OSWorld 81.8%).
        if after.isalpha() and suffix != "%":
            if currency and after.upper() in "BMKT":
                value *= {"B": 1e9, "M": 1e6, "K": 1e3, "T": 1e12}[after.upper()]
                end += 1
            elif not currency and after.upper() in "BMKT":
                # v1.8.7: a magnitude letter on a non-currency number
                # followed by a count noun ("420M tokens", "2B
                # parameters") is a magnitude, not a version fragment.
                # Gaps build 2026-12-06 (G9a): the letter is
                # case-insensitive — "55k simulations", "40k", "420m
                # tokens" are the same magnitudes in lowercase, and
                # the Dec 6 paper writes them that way. "5x" (not in
                # BMKT) and "570s" stay excluded.
                # v1.8.10 (RC10, run-25 gap 6): "T" (trillion) joins
                # B/M/K, and the next word may sit after a hyphen
                # ("1M-token" — the word after "M" is "-token").
                # RC11 (run-29 gap 3): the following word must NAME a
                # count — a magnitude letter on a model size ("Bison
                # 31B answers", "560B Medical", "8B model") is the
                # model's size, not a count of billions. The count
                # noun may sit behind a modifier ("17B active
                # parameters", "280B total parameters", "8B activated
                # per token"); any other word ends the phrase.
                _words = re.findall(r"[A-Za-z]+", sentence[end + 1:end + 41])
                _word_spans = [(m.start(), m.end())
                               for m in re.finditer(r"[A-Za-z]+", sentence[end + 1:end + 41])]
                _mint = False
                _magnitude_noun = ""
                # RC11 maintenance (Dec 4, 2026; B2 controls): a
                # size-descriptor phrase ("a 4B agent", "27B dense
                # models") names a size, not a count — but the
                # nouns stay in the set, so a genuine count
                # ("served 4B agents", "evaluated 2M models")
                # still mints. A size descriptor must not be
                # rescued by the fallbacks below either.
                _size_descriptor = False
                _wi = 0
                _conj = 0
                while _wi < min(3 + _conj, len(_words)):
                    _w = _words[_wi]
                    _lw = _w.lower()
                    # Gaps build 2026-12-10 (run-40 gap 2): a
                    # conjunction shares the count noun — "1K and 2K
                    # images" names one noun for two magnitudes, and
                    # the "and" used to end the scan, so the first
                    # magnitude never minted. "and" followed by a lone
                    # magnitude letter (the next number's letter) is
                    # skipped as a pair; the window widens by one
                    # for the pair, so the scan still covers three
                    # content words. "and" alone is not a noun.
                    if _lw == "and" and _wi + 1 < len(_words) \
                            and len(_words[_wi + 1]) == 1 \
                            and _words[_wi + 1].upper() in "BMKT":
                        _wi += 2
                        _conj += 1
                        continue
                    # Gaps build 2026-12-06 (G9a): a word joined by a
                    # hyphen to the next word ("full-vehicle") is a
                    # compound part, not the count — skip it and keep
                    # looking, same rule as the ", which counts"
                    # fallback below ("multi-token-prediction" — the
                    # "token" there is not a token count).
                    if sentence[end + 1 + _word_spans[_wi][1]:
                                end + 1 + _word_spans[_wi][1] + 1] == "-" or \
                            (_word_spans[_wi][0] > 0 and sentence[
                                end + _word_spans[_wi][0]:
                                end + 1 + _word_spans[_wi][0]] == "-"):
                        _wi += 1
                        continue
                    if _lw in _GENERIC_MAGNITUDE_COUNT_NOUNS:
                        if _generic_is_size_descriptor(sentence, start, _lw):
                            _size_descriptor = True
                            break
                        _mint = True
                        _magnitude_noun = _lw
                        break
                    if _lw in _GENERIC_MAGNITUDE_MODIFIERS or _lw == "per":
                        _wi += 1
                        continue
                    break
                if not _mint and not _size_descriptor:
                    # RC11 (run-30 gap A1): a relative clause that
                    # attributes the count to the number ("572B, which
                    # counts the multi-token-prediction parameters")
                    # names the count too — the noun sits past the
                    # three-word window, but the "which counts" ties
                    # it to this number, unlike a bare later noun
                    # ("560B Medical MoE ... 25 billion active
                    # parameters" — the parameters belong to the 25
                    # billion, not the 560B, and no "which counts"
                    # ties them to it). A word joined by a hyphen to
                    # the next word ("multi-token-prediction") is a
                    # compound part, not the count — "token" there is
                    # not a token count.
                    _rel = re.match(
                        r",\s*which\s+counts?\s+(?:the\s+)?",
                        sentence[end + 1:end + 61], re.I)
                    if _rel:
                        _tail_text = sentence[end + 1 + _rel.end():end + 61]
                        for _tm in re.finditer(r"[A-Za-z]+", _tail_text):
                            if _tail_text[_tm.end():_tm.end() + 1] == "-":
                                continue
                            if _tm.group(0).lower() in _GENERIC_MAGNITUDE_COUNT_NOUNS:
                                _mint = True
                                _magnitude_noun = _tm.group(0).lower()
                                break
                            if _tm.start() > 30:
                                break
                if not _mint and not _size_descriptor and prev_sentence:
                    # RC11 (run-30 gap A1): the previous sentence is
                    # the list item's label ("- Parameters — 560
                    # billion total, ...") and this sentence continues
                    # the same item (it starts no new list item) — the
                    # label names the count for magnitude numbers in
                    # the continuation ("572B, which counts the
                    # multi-token-prediction head" is a parameter
                    # count; the sidebar's 572B vs the card's 560B).
                    if not re.match(r"\s*[-•*]\s", sentence):
                        _lm = re.match(
                            r"\s*[-•*]?\s*([A-Za-z]+)\s*[—:\-]\s", prev_sentence)
                        if _lm and _lm.group(1).lower() in _GENERIC_MAGNITUDE_COUNT_NOUNS:
                            _mint = True
                            _magnitude_noun = _lm.group(1).lower()
                # Gaps build 2026-12-10 (run-40 gap 2): a K magnitude
                # whose noun is "image"/"images" or "output"/
                # "outputs" is a RESOLUTION, not a count — "native
                # 1K and 2K outputs", "generate 1K and 2K images",
                # "one 1K output", "price per 1K image", "one flat
                # 2K image" are all output resolutions, and the
                # secondaries only align when the family is the
                # same. The mapping is unconditional for K + an
                # image/output noun: the Decoded's pricing sentences
                # carry no generation verb at all ("price per 1K
                # image"), so a cue gate missed most of them.
                # Residual risk, recorded: a dataset count written
                # "2K images" would read as a resolution — the
                # K-letter form for a count is rarer than the
                # resolution reading in model news, and no feed in
                # runs 40/41 uses it that way. A bare K with no noun
                # at all mints as a resolution too when the sentence
                # carries a generation cue ("upscale them to 4K and
                # 8K"). An "example" noun ("four-layer 2K example")
                # maps to resolution when the sentence has an image
                # cue — the example is an example AT 2K, not a count
                # of examples.
                if not _mint and not _size_descriptor and after.upper() == "K" \
                        and re.search(r"\b(?:generat\w*|upscal\w*|render\w*|"
                                      r"resolution|native|export\w*|launch\w*)\b",
                                      sentence, re.I):
                    _mint = True
                    _magnitude_noun = "resolution"
                if _mint and after.upper() == "K" and _magnitude_noun in (
                        "image", "images", "output", "outputs", "example"):
                    # A named collection containing N images is a count,
                    # not the resolution of an individual image.
                    _collection_count = (
                        _magnitude_noun in ("image", "images")
                        and re.search(r"\b(?:dataset|corpus|collection)(?:\s+of|\s+contains|"
                                      r"\s+includes|\s+comprises|\s+with)\s+(?:about\s+|over\s+)?$",
                                      sentence[max(0, start - 50):start], re.I)
                    )
                    if not _collection_count:
                        _magnitude_noun = "resolution"
                    else:
                        _magnitude_noun = "images"
                if _mint and after.upper() == "K" and _magnitude_noun == "examples" \
                        and re.search(r"\b(?:image\w*|output\w*|generat\w*|"
                                      r"upscal\w*|render\w*|resolution|native|"
                                      r"export\w*|launch\w*)\b", sentence, re.I):
                    _magnitude_noun = "resolution"
                if _mint:
                    value *= {"B": 1e9, "M": 1e6, "K": 1e3, "T": 1e12}[after.upper()]
                    end += 1
                else:
                    continue
            else:
                continue
        if re.match(r"\s*(?:times|fold)\b", sentence[end:], re.I):
            continue
        numbers.append({
            "start": start, "end": end, "value": value,
            "raw": sentence[start:end].strip(), "unit": unit, "currency": currency,
            # RC11 (run-30 gap A1): the count noun the magnitude
            # letter's rule found ("parameters" for "572B, which
            # counts ... parameters") — the caller uses it as the
            # family, so the number is not re-keyed by a nearer cue
            # ("multi-token" would make it a tokens claim).
            "magnitude_noun": _magnitude_noun,
        })
    for m in _GENERIC_NUMBER_WORD_RE.finditer(sentence):
        value = _generic_number_word_value(m.group(1))
        if value is None:
            continue
        start, end = m.start(), m.end()
        if _generic_is_context_count(sentence, start, end):
            continue
        # A hyphenated fraction ("three-quarters", "two-thirds") is a
        # proportion, not a count of three — skip.
        if re.match(r"-(?:quarters?|thirds?|halves|half)\b", sentence[end:], re.I):
            continue
        if re.match(r"\s*(?:times|fold)\b", sentence[end:], re.I):
            continue
        # v1.8.10b (RC10b, run-26 gap 4): a word number immediately
        # followed by a hyphen + a duration unit ("six-hour timeout")
        # is a hyphenated modifier, not a count — the digit pass
        # already skips "6-hour" this way, but the word-number loop
        # had no hyphen check, so "six" minted and pooled with
        # pass@1's "1" as an ExploitGym task count. The retention
        # phrase is exempt, matching the digit pass ("thirty-day
        # retention" is a retention claim, not a modifier).
        if re.match(r"-\s*(?:hours?|minutes?|seconds?|days?|weeks?|months?|years?)\b",
                    sentence[end:], re.I) \
                and not re.match(r"-\s*days?\s+(?:data\s+)?retention\b",
                                 sentence[end:], re.I):
            continue
        # Gaps build 2026-12-06 (G10): the word form "percent" /
        # "per cent" after a number word is a percent unit too —
        # "three percent" is 3.0 percent, not a bare count of three.
        _pct = re.match(r"\s+(?:percent|per\s+cent)\b", sentence[end:], re.I)
        _unit = "count"
        if _pct:
            _unit = "percent"
            end += len(_pct.group(0))
        numbers.append({
            "start": start, "end": end, "value": float(value),
            "raw": sentence[start:end].strip(), "unit": _unit, "currency": "",
        })
    numbers.sort(key=lambda n: n["start"])
    return numbers


def _generic_product_base(token: str) -> str:
    return token.split()[0].split("-")[0].split(".")[0].lower()


# Subject stoplists (v1.8.7): a benchmark base ("mmlu", "gpqa",
# "hle", "frontiercode", "osworld", "cl-bench"), a size unit ("mb",
# "kb", "gb", "tb"), or a feed-header label ("coverage", "primary",
# "secondary") is never a measured subject — "coverage" came from a
# "COVERAGE — alfw.ai" header line, "mb"/"kb" from size units, and
# "cl-bench" from a benchmark name. Model family words are valid
# subjects on their own ("Fable", "Opus").
_GENERIC_SUBJECT_STOPLIST = {
    "mmlu", "gpqa", "hle", "humaneval", "frontiercode", "osworld",
    "cl", "cl-bench", "aa", "swe", "swe-bench", "math", "aime", "gsm8k",
    "mb", "kb", "gb", "tb", "coverage", "primary", "secondary",
    "tertiary", "benchmark", "score", "index", "lab",
    # RC11 (run-28 gap 2): BFCL/FCL is a benchmark, not a subject —
    # without it the primary's "FCL v4 (73.28%)" mints subject "fcl"
    # and the rival's "73.12% for DeepSeek" mints subject "bfcl".
    "bfcl", "fcl",
    # Subject-attribution build 2026-12-08 (Arch's brief, guard G1):
    # metric words are not owners. "WER" matched the all-caps
    # product path and became the subject of the run-39 WER figures
    # (4.39% / 2.55% / 13.26% / 11.99% all minted subject "wer").
    # "ASR" is the same class: a field word, not a system.
    "wer", "cer", "asr",
}


def _generic_subject_ok(display: str) -> bool:
    """True when a candidate subject token is a measured system, not
    a benchmark base, a size unit, or a header label."""
    base = display.split()[0].split("-")[0].split(".")[0].lower()
    if base in _GENERIC_SUBJECT_STOPLIST:
        return False
    # Subject-attribution build 2026-12-08 (guard G-version): a
    # versioned name ("ASR-1.0") is a version number, not a system —
    # the run-39 "almost 7 percentage point improvement over Cohere
    # Transcribe" minted subject "asr-1-0" from the competitor
    # "Ishiki-ASR-1.0" named in the same sentence.
    if re.fullmatch(r"[A-Z]{2,}-\d+(?:\.\d+)?", display.split()[0]):
        return False
    return True


# Subject-attribution build 2026-12-08: "word error rate" is a score
# for every purpose except identity — a WER figure is still a
# measurement on its benchmark (headline arms, bench index, rank,
# revision, prior-benchmark carry), it just never shares a key with
# a generic score.
_SCORE_FAMILIES = ("score", "word error rate")


# Delta families have no single owner by nature — a relative
# improvement ("14% lower than the best baseline") and a
# percentage-point gap ("within 0.3 points of X") describe a
# comparison between figures, not one system's measurement. An
# unclear owner is normal for them, never a reason to withhold the
# figure from comparison (the Dec 6 comparative-percents test pins
# relative improvements sharing across docs). The owner-unclear
# partition applies only to the other families.
_DELTA_FAMILIES = frozenset({"relative improvement", "percentage-point gap"})


def _owner_partition_applies(claim):
    """Whether an owner-unclear generic claim is withheld from
    comparison by the owner-unclear partition. The partition applies
    only to claims where the number is a property OF a system
    (a score, a WER, a speed, a price, a parameter count) — there
    an unclear owner is a real abstention. It does NOT apply to:
    * Deltas — a relative % change or a percentage-point gap
      describes a comparison, not one system's measurement. Detect
      it by the family OR the rel_direction flag: the P2
      speed/memory deltas carry family "speed"/"memory" with
      rel_direction set, and the Fix 3 tokens delta carries family
      "tokens" the same way — the family alone never sees them.
    * Count-noun families — 26 modules, 1,829 CVEs, six
      benchmarks: the figure counts things, not a system, so
      "unstated" is its complete identity. The system-property
      counts are the exception: a parameter / layer / context /
      size count IS a system's property ("450M parameters"), so an
      unclear owner there is a real abstention and the partition
      applies."""
    if claim.get("metric", "") in _DELTA_FAMILIES or claim.get("rel_direction"):
        return False
    if claim.get("metric", "") in _GENERIC_COUNT_NOUN_FAMILIES - {
            "parameters", "layers", "context", "size"}:
        return False
    return True


# --- Subject attribution (gaps build 2026-12-08-subject, Arch's brief) -----
#
# Every generic claim now carries an OWNER: the system the number was
# measured on, the text that supports it, and whether it is bound.
# A number whose sentence does not establish ownership is "owner
# unclear" and stays out of agreement/conflict scoring — compare
# partitions such claims into the owner_unclear bucket instead of
# pooling them by value alone.
#
# Owner determination, first hit wins:
#   1. respectively-pair — "<A> and <B> <verb> <X> and <Y>
#      respectively" binds A->X, B->Y (with the sentence's benchmark).
#   2. sentence-lead — "<Owner> <scoring-verb> ..." (S1), "On
#      <Bench>, <Owner> <scoring-verb> ..." (S2), a line label
#      "<Owner>:" (S3), a reporting verb ("Cohere says <Owner>
#      <verb>"), or a second clause ("... and <Owner> <verb>").
#   3. the existing subject machinery (_generic_subject, the
#      exactly-one rule, pair inheritance), with the comparator
#      guards below.
# "beats" is never a sentence-lead verb and never a metric cue: in
# "Transcribe 2 beats it by a wide margin: 4.39% against 7.84%"
# the 7.84% is the loser's figure, not the winner's.

# One owner-phrase token: a capitalised word (with an optional
# dotted version suffix — "GPT-5.6", not "GPT-5"), a version token,
# or a size token ("2B-parameter", "450M", "v3") — plus a lowercase
# hyphenated descriptor ("large-v3" in "Whisper large-v3"), which
# lets the phrase reach its verb; the slug builder drops descriptors.
# The dotted suffix requires a digit after each dot, so a
# sentence-final period is never swallowed into the token.
_OWNER_TOKEN = r"(?:[A-Z][\w-]*(?:\.\d+[\w.-]*)?|\d+(?:\.\d+)*[A-Za-z-]*|v\d+(?:\.\d+)*[A-Za-z]*|[a-z]+-[A-Za-z0-9]+)"
_OWNER_PHRASE = _OWNER_TOKEN + r"(?:\s+" + _OWNER_TOKEN + r"){0,2}"
_SCORING_VERB = (r"(?i:scores?|scored|achieves?|achieved|averages?|averaged|"
                 r"posts?|posted|marks?|marked|records?|recorded|"
                 r"reaches?|reached|leads?|led|matches|matched|manages(?:\s+to)?|"
                 r"identifies|identified)")
# Verbs the comma-phrase variant may NOT use: "matched" names the
# thing matched, not the thing measured ("Nano matched that earlier
# model's accuracy and posted 5.22%" — the 5.22 is Nano's, but only
# "posted" says so); "leads"/"manages" are likewise indirect.
# "identified" joins them: after a comma it is a participial use
# ("the model, identified as X, ..."), not a measurement.
_COMMA_VERB_EXCLUDED = {"matched", "leads", "led", "manages",
                         "identified", "identifies"}
_OWNER_INVALID_FIRST = frozenset({
    "the", "a", "an", "it", "this", "that", "they", "we", "you", "he",
    "she", "its", "their", "his", "her", "our", "your", "my",
    "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten",
    # Months and dates are labels, not owners.
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday",
    # Benchmark words: a phrase that starts with one of these is the
    # benchmark, not the measured system ("Open Universal Arabic ...").
    "open", "universal", "asr", "leaderboard", "benchmark", "fleurs",
    "chime", "gpqa", "mmlu", "swe", "bench", "hle", "frontier",
    "terminal", "exploitgym",
    # Metric words: "WER" is the measurement, never the owner.
    "wer", "cer", "score", "accuracy", "error", "rate",
    # Common sentence words and language names: a phrase starting
    # with one of these is prose, not a system ("Across six ...",
    # "For English, ..."). Also used by the merge gates' systems
    # count, so a sentence-initial preposition never counts as a
    # named system.
    "for", "on", "in", "at", "with", "from", "by", "across", "over",
    "under", "into", "about", "between", "through", "during",
    "against", "within", "without", "upon", "among", "toward",
    "towards", "along", "around", "behind", "beyond", "plus",
    "except", "until", "since", "than", "then", "thus", "such",
    "same", "other", "another", "own", "just", "also", "even",
    "still", "now", "here", "there", "where", "which", "who",
    "whom", "whose", "what", "how", "why", "not", "never",
    "always", "often", "once", "each", "every", "most", "more",
    "less", "first", "second", "all", "any", "both", "per", "via",
    "new", "old",
    "english", "arabic", "french", "german", "spanish", "chinese",
    "japanese", "korean", "hindi", "portuguese", "italian", "dutch",
    "russian",
})
# A single-token phrase that is only an organisation is not an owner
# ("Cohere scores 4.39%" is Transcribe 2's figure, not Cohere's).
# "Mistral" is deliberately absent: it is a model family in the
# registry, so "Mistral scores ..." may own the figure.
_OWNER_ORG_WORDS = frozenset({
    "cohere", "openai", "elevenlabs", "microsoft", "nvidia", "google",
    "meta", "amazon", "apple", "anthropic", "deepseek", "kimi", "xai",
})
_VERSION_SIZE_TOKEN_RE = re.compile(r"^(?:v?\d+(?:\.\d+)*|\d+[BMK])$")


def _owner_phrase_slug(phrase: str) -> str:
    """Slug for an owner phrase. Size descriptors drop out
    ("2B-parameter Transcribe 2" -> "transcribe-2"; "Whisper
    large-v3" -> "whisper"); the rest join with hyphens. A bare
    size token ("450M") drops only when it LEADS the phrase (a size
    prefix); anywhere else it is the model's version ("Bison 31B"
    -> "bison-31b", "GigaChat 4 708B" -> "gigachat-4-708b"), and
    dropping it would split one model into two subjects."""
    toks = []
    for i, t in enumerate(phrase.split()):
        if re.match(r"^[a-z]+-", t):
            continue  # lowercase descriptor like "large-v3"
        if re.match(r"^\d", t) and ("-" in t or (i == 0 and re.fullmatch(r"\d+[BMK]", t))):
            continue  # size descriptor like "2B-parameter", "450M"
        toks.append(t)
    return re.sub(r"[^a-z0-9]+", "-", " ".join(toks).lower()).strip("-")


def _owner_phrase_valid(phrase: str) -> bool:
    """True when a candidate owner phrase names a measured system."""
    toks = phrase.split()
    if not toks:
        return False
    first = toks[0].lower()
    if first in _OWNER_INVALID_FIRST:
        return False
    if len(toks) == 1 and first in _OWNER_ORG_WORDS:
        return False
    if any(t.lower() in _OWNER_INVALID_FIRST for t in toks):
        return False
    # A phrase of only numbers/dates is a label, not an owner.
    if all(re.match(r"^\d", t) for t in toks):
        return False
    # A phrase STARTING with a bare number is a count, not an owner
    # ("829 CVEs" — the thousands fragment of "1,829 CVEs"). A
    # number-first token is allowed only when it carries a size unit
    # ("2B-parameter", "450M"), which the slug builder drops anyway.
    if re.match(r"^\d", toks[0]) and not re.match(
            r"^\d+(?:\.\d+)?(?:[BMK]|[A-Za-z]+-?parameters?)$", toks[0]):
        return False
    # At least one token must start with a capital letter (a name),
    # not just a size or version token.
    if not any(re.match(r"^[A-Z]", t) for t in toks):
        return False
    return True


def _owner_phrase_is_model(phrase: str) -> bool:
    """True when a candidate owner phrase is a plausible MODEL name,
    not a topic or a company. A multi-word name is a model
    (\"Transcribe 2 Nano\", \"Cohere Transcribe\"); a single token is
    one only when it is a registry model (\"Argon\", \"Mistral\") or
    carries a version/size digit (\"GPT-6\", \"v1.1\", \"450M\"). A
    bare single capital word (\"Wiki\", \"Stainless\") is a topic or a
    company, never a model — it must not own a figure as a line
    label, and it must not count as a system in the ambiguous-sentence
    gate (the Nov 9 \"Wiki:\" label bound the 420M corpus count to
    \"wiki\", and \"Wiki\"/\"Stainless\" blocked the 420M subject merge)."""
    toks = phrase.split()
    # Name tokens only: a lowercase hyphenated descriptor ("large-v3",
    # "high-severity") is not a name — "high-severity Firefox" is one
    # name token (Firefox), not a two-token model name.
    name_toks = [t for t in toks if not re.match(r"^[a-z]+-", t)]
    if len(name_toks) >= 2:
        return True
    if _MODEL_TOKEN_RE.search(phrase):
        return True
    if re.search(r"\d", phrase):
        return True
    return False


_SENTENCE_LEAD_RE = re.compile(
    r"^(?:(?i:the)\s+)?"
    r"(?:(?P<size>\d+(?:\.\d+)?[A-Za-z]*-?(?:parameters?|[BMK]))\s+)?"
    r"(?P<phrase>" + _OWNER_PHRASE + r")"
    r"(?:,\s*(?P<comma>[^,]{1,80}?))?\s+"
    r"(?:(?i:also|even|still|now|just)\s+)?"
    r"(?P<verb>" + _SCORING_VERB + r")\b")
_MID_OWNER_RE = re.compile(
    r"(?:(?i:,?\s+and\s+|;\s+|—\s+|:\s+|says\s+|said\s+|reports\s+|reported\s+))"
    r"(?P<phrase>" + _OWNER_PHRASE + r")\s+"
    r"(?P<verb>" + _SCORING_VERB + r")\b")
_LINE_LABEL_RE = re.compile(
    r"^(?:(?i:the)\s+)?(?P<phrase>" + _OWNER_PHRASE + r")\s*:\s")
_ON_BENCH_PREFIX_RE = re.compile(
    r"^(?i:on|in|for|at)\s+(?:[^,]|,\d){1,80}?,(?!\d)\s*")


def _sentence_owners(sentence: str):
    """Clause owners in a sentence: a list of (verb_end, slug,
    display, evidence) — the nearest preceding entry owns a number.
    S1: the sentence lead ("Transcribe 2 Nano also manages to ...").
    S2: the same lead after an "On <Bench>," prefix. S3: a line
    label ("Transcribe 2 Nano: 450M ..."). Plus a reporting verb
    ("Cohere says Transcribe 2 scored ...") and a second clause
    ("... and Nano scores ..."), so a compound sentence never gives
    the second clause's figures to the first clause's owner."""
    owners = []

    def _try_lead(text: str, base: int, evidence_prefix: str = ""):
        m = _SENTENCE_LEAD_RE.match(text)
        if not m:
            return
        phrase = m.group("phrase")
        verb = m.group("verb").lower()
        if m.group("comma") and verb.split()[0] in _COMMA_VERB_EXCLUDED:
            return
        if not _owner_phrase_valid(phrase):
            return
        slug = _owner_phrase_slug(phrase)
        if not slug:
            return
        owners.append((base + m.end("verb"), slug, phrase,
                       (evidence_prefix + text[:m.end("verb")]).strip()))

    _try_lead(sentence, 0)
    if not owners:
        # S2: "On <Bench>, <Owner> <verb> ..."
        pm = _ON_BENCH_PREFIX_RE.match(sentence)
        if pm:
            _try_lead(sentence[pm.end():], pm.end())
            if not owners:
                # A descriptive comma-phrase may sit between the
                # bench prefix and the lead ("On CHiME-6, a test of
                # real conversations recorded on distant microphones
                # in homes, Transcribe 2 scores 13.26%") — skip one
                # more comma-phrase (<=80 chars) and try the lead
                # again. The lead regex itself handles one comma-phrase
                # after the owner, so this only fires when the phrase
                # precedes the owner entirely.
                rest = sentence[pm.end():]
                cm = re.match(r"[^,]{1,80}?,(?!\d)\s*", rest)
                if cm:
                    _try_lead(rest[cm.end():], pm.end() + cm.end())
    if not owners:
        # S3: a line label owns the numbers on its line — but only
        # when the label names a MODEL ("Transcribe 2 Nano: 450M
        # ..."). A bare topic word ("Wiki:") is a section label, not
        # an owner (see _owner_phrase_is_model).
        lm = _LINE_LABEL_RE.match(sentence)
        if lm:
            phrase = lm.group("phrase")
            if _owner_phrase_valid(phrase) and _owner_phrase_is_model(phrase):
                slug = _owner_phrase_slug(phrase)
                if slug:
                    owners.append((lm.end(), slug, phrase,
                                   sentence[:lm.end()].strip()))
    for m in _MID_OWNER_RE.finditer(sentence):
        phrase = m.group("phrase")
        verb = m.group("verb").lower()
        if not _owner_phrase_valid(phrase):
            continue
        slug = _owner_phrase_slug(phrase)
        if not slug:
            continue
        owners.append((m.end("verb"), slug, phrase,
                       sentence[max(0, m.start("phrase")):m.end("verb")].strip()))
    owners.sort(key=lambda o: o[0])
    return owners


_RESPECTIVELY_RE = re.compile(
    r"(?P<a>" + _OWNER_PHRASE + r")\s+and\s+"
    r"(?P<b>" + _OWNER_PHRASE + r")\s+"
    r"(?P<verb>" + _SCORING_VERB + r")\s+"
    # A clause may sit between the verb and the figures ("lead the
    # open-weight models we evaluated across six long-form English
    # datasets, at 7.77% and 8.20% WER respectively") — allow up to
    # 150 chars of digit-free, sentence-boundary-free text, so the
    # pair still has to be the sentence's own figures.
    r"(?:[^.;\d]{0,150}?)?"
    r"(?P<x>[\d,]+(?:\.\d+)?)\s*%?\s+and\s+"
    # A metric word may sit between the second figure and
    # "respectively" ("8.20% WER respectively").
    r"(?P<y>[\d,]+(?:\.\d+)?)\s*%?\s+(?:[A-Z]{2,}\s+)?respectively\b")


def _respectively_benchmark(sentence: str, resp_end: int) -> str:
    """The benchmark named right after "respectively" ("... 19.96%
    and 22.29% respectively on the Open Universal Arabic ASR
    Leaderboard")."""
    tail = sentence[resp_end:resp_end + 120]
    m = re.match(r"\s*(?:on|in|at|for)\s+(?:the\s+)?", tail, re.I)
    if not m:
        return ""
    rest = tail[m.end():]
    for p in sorted(_GENERIC_BENCHMARK_PHRASES, key=len, reverse=True):
        if rest.lower().startswith(p.lower()):
            return p
    cm = _GENERIC_CAMEL_RE.match(rest)
    if cm:
        return cm.group(0)
    return ""


def _respectively_owners(sentence: str, numbers):
    """Map num_start -> (slug, display, evidence, benchmark) for an
    explicit "<A> and <B> <verb> <X> and <Y> respectively" pair.
    Sentence-local binding only — no registry broadening."""
    m = _RESPECTIVELY_RE.search(sentence)
    if not m:
        return {}
    a, b = m.group("a"), m.group("b")
    if not _owner_phrase_valid(a) or not _owner_phrase_valid(b):
        return {}
    try:
        xv = float(m.group("x").replace(",", ""))
        yv = float(m.group("y").replace(",", ""))
    except ValueError:
        return {}
    # The two numbers, in order, must be numbers of this sentence.
    nums = [n for n in numbers
            if abs(float(n["value"]) - xv) < 1e-9
            or abs(float(n["value"]) - yv) < 1e-9]
    if len(nums) < 2:
        return {}
    x_num = next((n for n in nums if abs(float(n["value"]) - xv) < 1e-9), None)
    y_num = next((n for n in nums if abs(float(n["value"]) - yv) < 1e-9), None)
    if x_num is None or y_num is None or x_num is y_num:
        return {}
    bench = _respectively_benchmark(sentence, m.end())
    evidence = sentence[m.start("a"):m.end()].strip()
    return {
        x_num["start"]: (_owner_phrase_slug(a), a, evidence, bench),
        y_num["start"]: (_owner_phrase_slug(b), b, evidence, bench),
    }


_COMPARATOR_WORD_RE = re.compile(
    r"(?:than|compared\s+with|compared\s+to|versus|vs\.?|against|as|"
    r"beats?|outperform\w*|edges?\s+out|surpass\w*|outscor\w*|"
    r"trails?|lags?|behind|above|below)\s*$", re.I)
_NAME_WORD_RE = re.compile(
    r"(?:[A-Z][\w-]*|v?\d+(?:\.\d+)?[A-Za-z]*|\d+[BMK]|[a-z]+-[A-Za-z0-9]+)\s*$")
_COMPARATIVE_VERB_RE = re.compile(
    r"\b(?:beats?|outperform\w*|edges?\s+out|surpass\w*|outscor\w*)\b[^.;]{0,80}$",
    re.I)


def _model_token_is_comparator(sentence: str, tok_start: int, tok_end: int,
                             num_start: int = None) -> bool:
    """True when a model token is named only as the thing measured
    AGAINST, not the measured subject. Covers (i) a comparator
    immediately before the name ("beats ElevenLabs Scribe v3" — the
    token "Scribe" is preceded by the comparator through the name's
    own words); (ii) "than both A and B" lists (the second item is
    preceded by "and", the first by "than both"); (iii) "<verb> both
    A and B" lists ("edges out both ... and Mistral ..."); (iv)
    "<verb> ... including A and B" lists ("outperform commercial
    APIs including X and Y"). The run-39 "beats" family — beats,
    outperform, edges out, surpass — was missing from every
    exclusion list, which is how a beaten model became the subject
    of the winner's figures (5.22% -> "mistral", 450M -> "mistral",
    5.38% -> "mistral")."""
    # A possessive right after the token ("compared with Argon's 50")
    # vetoes the comparator reading, as it does the baseline reading:
    # the model owns the following figure, it is not the thing
    # measured against. The veto fires only when the target number is
    # AFTER the token — the possessive owns THAT number. A token after
    # the target number ("... at 5.38% and Mistral's ... at 5.31%"
    # for the 5.38) owns a LATER figure, so it stays a comparator
    # object for this one.
    if num_start is not None and num_start > tok_end and \
            sentence[tok_end:tok_end + 8].lstrip().startswith("'s"):
        return False
    tail = sentence[max(0, tok_start - 120):tok_start]
    # (i) strip the token's own name-words, then a "both", then look
    # for a comparator marker.
    t = tail
    for _ in range(3):
        m = _NAME_WORD_RE.search(t)
        if not m:
            break
        t = t[:m.start()]
    t = re.sub(r"\bboth\s+$", "", t, flags=re.I)
    if _COMPARATOR_WORD_RE.search(t):
        return True
    # First item of an "including"-list right after the word.
    m_inc = re.search(r"\bincluding\s+$", t, re.I)
    if m_inc and _COMPARATIVE_VERB_RE.search(t[:m_inc.start()]):
        return True
    # (ii)-(iv) second item of an "and"-list: strip "and", then the
    # first item's trailing figure ("at 5.38%") and name-words. The
    # "and" must join items of ONE comparator list, so the first item
    # has to be introduced by "both" or "including": a bare
    # comparator before the first item means the comparison is already
    # complete ("X beats Y and Z scores ...") and Z is a new subject,
    # not a comparator object.
    m_and = re.search(r"\band\s+$", tail, re.I)
    if not m_and:
        return False
    t2 = tail[:m_and.start()]
    t2 = re.sub(r"(?:\bat\s+)?[\d,]+(?:\.\d+)?\s*%?\s*$", "", t2, flags=re.I)
    for _ in range(3):
        m = _NAME_WORD_RE.search(t2)
        if not m:
            break
        t2 = t2[:m.start()]
    t2_both, n_both = re.subn(r"\bboth\s+$", "", t2, flags=re.I)
    if n_both and _COMPARATOR_WORD_RE.search(t2_both):
        return True
    m_inc2 = re.search(r"\bincluding\s+$", t2, re.I)
    if m_inc2 and _COMPARATIVE_VERB_RE.search(t2[:m_inc2.start()]):
        return True
    # (v) a bare "<comparative-verb> A and B" list — no "both", no
    # "including" ("beats ElevenLabs' Scribe v3 and Mistral's ...",
    # "beats two commercial APIs on English: ElevenLabs Scribe v3
    # and Mistral ..."). The first item is introduced by the verb
    # itself, so the "both"/"including" requirement above never
    # fires — and the beaten second item became the subject of the
    # winner's figures (Cohere's 450M and Pondero's 5.22% both read
    # as "mistral"). The caution the "both"/"including" requirement
    # encodes is the "X beats Y and Z scores ..." shape, where Z is
    # a NEW subject, not a list item — so the bare-verb case fires
    # only when the token is NOT followed by a scoring verb (after
    # its own possessive and name-words): a token followed by
    # "scores"/"achieves"/... starts a new clause and is a subject;
    # a token followed by more name-words, a possessive, or the end
    # of the sentence is the list's second item.
    if _COMPARATIVE_VERB_RE.search(t2) or _COMPARATOR_WORD_RE.search(t2):
        _after = sentence[tok_end:tok_end + 60]
        _after = re.sub(r"^'s\s+", "", _after)
        for _ in range(3):
            _m = _NAME_WORD_RE.search(_after)
            if not _m:
                break
            _after = _after[_m.end():]
        _after = _after.lstrip()
        if not re.match(_SCORING_VERB, _after):
            return True
    return False


def _owner_slug_equivalent(a: str, b: str) -> bool:
    """Two owner slugs name the same system when they are equal, or
    one is a trailing-token suffix of the other ("nano" is the
    trailing token of "transcribe-2-nano", so the docs that call the
    model "Nano" and the docs that call it "Transcribe 2 Nano" agree
    on the owner). A bare version/size token never qualifies as the
    shorter side ("v3" is not an alias for "scribe-v3"), and a
    prefix is not a suffix ("transcribe-2" is not "transcribe-2-nano")."""
    if not a or not b or a == b:
        return a == b
    at, bt = a.split("-"), b.split("-")
    for short, long_ in ((at, bt), (bt, at)):
        if len(short) < len(long_) and long_[-len(short):] == short:
            if not _VERSION_SIZE_TOKEN_RE.fullmatch("-".join(short)):
                return True
    return False


def _claim_sentence_systems(span: str) -> List[str]:
    """Distinct systems named in a claim's sentence (its span).
    Registry model tokens (longest match wins per overlapping run)
    plus valid capitalised owner phrases, with adjacent phrases
    merged when the gap between them is at most 4 chars and holds
    no semicolon (a multi-word name the 3-token phrase cap split,
    or a possessive "'s " join -- "Cohere Transcribe 2 Nano" is one
    system, not two). A single all-caps token ("OLC") or a
    single-letter token ("V" in "ΔV") never counts, and a phrase
    overlapping a model-token span is the model token, not a second
    system. A sentence that names two or more systems is ambiguous
    about which one owns an unstated number in it -- the merge gates
    use this to refuse a value-only attachment there, while a
    sentence naming zero or one system leaves the merge's
    unique-value discipline intact."""
    span = span or ""
    # Model tokens: keep the longest match per overlapping run
    # ("GPT-5.6 Cyber" is one system, not "GPT-5" plus "GPT-5.6 Cyber").
    model_spans = []  # (start, end, slug)
    for m in _MODEL_TOKEN_RE.finditer(span):
        s, e = m.start(1), m.end(1)
        slug = _model_slug(m.group(1))
        if any(s >= a and e <= b for a, b, _ in model_spans):
            continue
        model_spans = [(a, b, sl) for a, b, sl in model_spans
                       if not (a >= s and b <= e)]
        model_spans.append((s, e, slug))
    items = list(model_spans)
    for m in re.finditer(_OWNER_PHRASE, span):
        phrase = m.group(0)
        if any(m.start() < b and m.end() > a for a, b, _ in model_spans):
            continue
        toks = phrase.split()
        if len(toks) == 1 and (toks[0].isupper() or len(toks[0]) < 2):
            continue
        if not _owner_phrase_valid(phrase):
            continue
        if not _owner_phrase_is_model(phrase):
            continue
        slug = _owner_phrase_slug(phrase)
        if slug:
            items.append((m.start(), m.end(), slug))
    items.sort(key=lambda t: t[0])
    merged = []
    for s, e, slug in items:
        if merged:
            ps, pe, pslug = merged[-1]
            gap = span[pe:s]
            if s - pe <= 4 and ";" not in gap:
                merged[-1] = (ps, e, pslug if pslug == slug else pslug + "-" + slug)
                continue
        merged.append((s, e, slug))
    slugs = []
    for _, _, slug in merged:
        if not any(_owner_slug_equivalent(s, slug) for s in slugs):
            slugs.append(slug)
    return slugs


def _generic_subject(sentence: str, num: Dict, numbers: List[Dict]) -> Tuple[str, str]:
    """The measured subject of one number: the nearest model token in
    the segment since the previous number (a model token — "Fable
    5.2", "Opus 5.5" — outranks a product token), else the nearest
    product token, else a bare capitalized model-family word
    ("Fable", "Opus"), else the first product token after the number
    introduced by "for"/"by" before the next number. Returns (slug,
    display), ("", "") when the sentence names no measured system for
    this number — the claim is then subject-less and the merge pass in
    compare_documents attaches it to the one stated-subject group with
    the same identity, or leaves it standing on its own."""
    prev_end = 0
    for n in numbers:
        if n["end"] <= num["start"] and n["end"] > prev_end:
            prev_end = n["end"]
    next_start = len(sentence)
    for n in numbers:
        if n["start"] >= num["end"] and n["start"] < next_start:
            next_start = n["start"]
    seg_before = sentence[prev_end:num["start"]]
    seg_after = sentence[num["end"]:next_start]

    def _slug(display: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", display.lower()).strip("-")

    # Model tokens first: "Fable 5.2 49.1%" is Fable 5.2's score.
    # Worker B (v1.8.9 correction): a model named as a comparison
    # BASELINE is never the subject — "about 60% fewer blocks with
    # Fable 5.2 compared with Fable 5.1" is Fable 5.2's 60%, not
    # Fable 5.1's (the nearest token before the number). Baseline
    # tokens (immediately preceded by than / compared with|to /
    # versus / vs / against / as) are skipped; the nearest
    # non-baseline token wins. If every token in the segment is a
    # baseline, fall through to the other subject sources below
    # instead of returning the baseline.
    # v1.8.10 (RC10, run-23 gap 9): a name inside a comma-delimited
    # appositive ("Anthropic, the maker of the Claude chatbot, made
    # its Nasdaq debut...") is descriptive, not the sentence's subject
    # — the company raising the money is. A token inside such a span
    # never counts as the subject on any path below; the claim falls
    # through to subject-less instead of misattributing the figure to
    # the product. An appositive span is a comma pair whose inner text
    # opens with an article or a descriptive lead ("the maker of",
    # "best known for", "behind", "known for") — a comma-separated
    # LIST of names ("Fable 5.2, Opus 5.5, and Mythos scored...") does
    # not open that way and is untouched.
    _appositives = []
    for _cm in re.finditer(r",", seg_before):
        _nxt = seg_before.find(",", _cm.start() + 1)
        if _nxt == -1:
            continue
        _inner = seg_before[_cm.start() + 1:_nxt].strip()
        if re.match(r"(?:the\s+|a\s+|an\s+|best known\b|maker of\b|creator of\b|behind\b|known for\b)",
                    _inner, re.I):
            _appositives.append((_cm.start(), _nxt))

    def _in_appositive(pos: int) -> bool:
        return any(a <= pos <= b for a, b in _appositives)

    model_before = list(_MODEL_TOKEN_RE.finditer(seg_before))
    for m in reversed(model_before):
        if _in_appositive(m.start()):
            continue
        if _model_token_is_baseline(seg_before, m.start(),
                                    seg_before[m.end():]):
            continue
        # Subject-attribution build 2026-12-08 (guard G3): a model
        # named only as the thing measured against — including the
        # "beats" family the baseline check never covered — is never
        # the subject. Positions are sentence-absolute for the
        # comparator lookback (the comparator may sit before this
        # segment's start, e.g. "edges out both X at 5.38% and ...").
        if _model_token_is_comparator(sentence, prev_end + m.start(1),
                                      prev_end + m.end(1), num["start"]):
            continue
        display = m.group(1)
        return _model_slug(display), display
    tokens_before = [
        m for m in _GENERIC_PRODUCT_RE.finditer(seg_before)
        if _generic_product_base(m.group(1)) not in _GENERIC_PRODUCT_BASE_STOPLIST
        and _generic_subject_ok(m.group(1))
        and not _in_appositive(m.start())
    ]
    if tokens_before:
        display = tokens_before[-1].group(1)
        return _slug(display), display
    # Bare capitalized model-family word ("Fable", "Opus", "Mythos").
    fam_before = [m for m in re.finditer(r"\b([A-Z][a-z]+)\b", seg_before)
                  if m.group(1).lower() in _MODEL_FAMILY_WORDS
                  and not _in_appositive(m.start())]
    if fam_before:
        display = fam_before[-1].group(1)
        return _slug(display), display
    for m in _MODEL_TOKEN_RE.finditer(seg_after):
        before = seg_after[max(0, m.start() - 12):m.start()]
        if re.search(r"\b(?:for|by)\s*$", before):
            display = m.group(1)
            return _model_slug(display), display
    for m in _GENERIC_PRODUCT_RE.finditer(seg_after):
        if _generic_product_base(m.group(1)) in _GENERIC_PRODUCT_BASE_STOPLIST:
            continue
        if not _generic_subject_ok(m.group(1)):
            continue
        before = seg_after[max(0, m.start() - 12):m.start()]
        if re.search(r"\b(?:for|by)\s*$", before):
            display = m.group(1)
            return _slug(display), display
    return ("", "")


def _generic_metric(sentences: List[str], sent_idx: int, num: Dict,
                    numbers: List[Dict], _seen: frozenset = frozenset()) -> Optional[str]:
    """Metric family for one number, or None (metric-less numbers are
    skipped — the fallback is bounded, not a number vacuum).

    Region 1: the nearest cue within 20 chars — a cue before the
    number counts double (the metric usually follows the number:
    "16 percentage points", "81 findings", "9% ... memory"), and a
    cue belongs to its NEAREST number: a cue that sits between two
    numbers is claimed by the nearer one ("23% faster with 9%" — the
    "faster" belongs to the 23%, not the 9%). A cue whose span wraps
    the number ("reported 304 ... to maintainers") counts as adjacent.
    On a near-tie (within 2) the before-cue wins only when its family
    is verb-driven ("sampled 166 exploits" is a sample count;
    "achieved 40.3% recall" is a recall, not a generic score).
    Region 2: a comparison marker ("compared with", "up from",
    "versus") between the nearest preceding number and this one hands
    this number the preceding number's metric — a baseline inherits
    its metric — except derived families (a percentage-point gap, a
    relative improvement) never hand their metric down: the walk
    continues to the value number behind them.
    Region 3: the nearest cue in the same clause within 60 chars,
    then the whole sentence (a "modules" cue two clauses over still
    belongs to a bare "26 auth" when no closer cue exists).
    Region 4: a bare count sentence ("produced 166.") inherits the
    previous sentence's most recently mentioned figure's metric, when
    a production verb precedes the number in the same clause.
    A "refrain" in the sentence reframes "exploit" as avoidance
    ("refrained from exploiting them in 99.93%") — the plain exploit
    cue is excluded there, so the figure is an avoidance rate, not an
    exploit count.
    """
    sentence = sentences[sent_idx]
    refrain = bool(re.search(r"\brefrain\w*\b", sentence))
    # v1.8.9 (run-20 gap 14): a stated uncertainty is not a gap —
    # "Its published uncertainty for Neon is plus or minus 0.94
    # percentage points" is the published margin on a score, not a
    # percentage-point gap between two figures. The "percentage
    # points" cue below would claim it as a gap, so the uncertainty
    # check fires first: the number right after "plus or minus" /
    # "±" / "margin of error", or the number in an "uncertainty"
    # sentence followed by "percentage point(s)".
    _before30 = sentence[max(0, num["start"] - 30):num["start"]]
    if _GENERIC_UNCERTAINTY_BEFORE_RE.search(_before30):
        return "uncertainty"
    if _GENERIC_UNCERTAINTY_SENT_RE.search(sentence) and \
            re.search(r"percentage\s+points?\b",
                      sentence[num["end"]:num["end"] + 25], re.I):
        return "uncertainty"
    # Gaps build 2026-12-10 (run-40 gap 2): an Elo list spans
    # sentences. The model card's "1,072 Elo for Nano Banana 3"
    # is followed by "1,040 for the new model and 1,098 for 2.1"
    # and "1,109 for Nano Banana 3 and 997 for GPT-Image-2.5
    # Sunburst", with no "Elo" in the later sentences — so the
    # 1,040 was misread as a "models" count (the word "model" in
    # "for the new model" is the subject, not a count) and the
    # rest never minted at all. A bare integer in the Elo range
    # (100–3000), followed by "for", in this sentence or the two
    # before it carrying an "Elo" cue, is an Elo score. Percents,
    # currency, magnitudes and sizes never reach here (they are
    # handled by their own passes); the range keeps small counts
    # ("3 for the new model") out.
    if not num.get("currency") and num.get("unit") in ("", "count") \
            and float(num["value"]).is_integer() \
            and 100 <= float(num["value"]) <= 3000 \
            and re.match(r"\s*for\s+", sentence[num["end"]:num["end"] + 12]):
        earlier = sentences[max(0, sent_idx - 2):sent_idx]
        # A bare "150 for each team" must not inherit an earlier Elo
        # merely because it is nearby. Require a paired rating list
        # and an explicit comparison/evaluation cue for carry-over.
        if (re.search(r"\bElo\b", sentence)
                or (any(re.search(r"\bElo\b", s) for s in earlier)
                    and re.search(r"\b(?:compar\w*|evaluat\w*|benchmark\w*|rating\w*|"
                                  r"reports?\b|layer decomposition)\b", sentence, re.I)
                    and len(re.findall(r"\b\d[\d,]*\s+for\s+", sentence)) >= 2)):
            return "score"
    # v1.8.7 Region 0 (fraction): a numerator followed by "of <number>
    # <count-noun>" takes that noun's family ("41 of 57 facts" — the
    # 41 is a facts count; the "facts" cue sits after the 57, so the
    # ordinary cue logic would hand it to the 57 instead).
    # Gaps build 2026-12-08 (run-39 gap 12a): the denominator may be
    # a number WORD ("five of six benchmarks") — the digit-only form
    # left "five" to be claimed by a distant cue ("parameters", from
    # "under one billion parameters" earlier in the sentence) while
    # "six" correctly minted as benchmarks. "benchmark" joins the
    # family map for the same reason.
    frac_m = re.match(r"\s*of\s+(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+([A-Za-z]+)",
                      sentence[num["end"]:num["end"] + 30])
    if frac_m:
        frac_word = frac_m.group(1).lower().rstrip("s")
        frac_family = {
            "fact": "facts", "token": "tokens", "block": "blocks",
            "agent": "agents", "subagent": "agents", "session": "sessions",
            "task": "tasks", "question": "tasks", "criteria": "score",
            "criterion": "score", "test": "tasks", "finding": "findings",
            "vulnerabilitie": "vulnerabilities", "exploit": "exploits",
            "patche": "patches", "patch": "patches",
            "component": "components", "module": "modules",
            "feature": "features", "benchmark": "benchmarks",
        }.get(frac_word)
        if frac_family:
            return frac_family
    # v1.8.7 Region 0 (CVE count): a number immediately followed by
    # a CVE token or a vulnerabilities noun names a vulnerability
    # count — "1,829 previously disclosed vulnerabilities" is a CVE
    # count, not a "findings disclosed" count. The "disclosed" cue
    # sits closer to the number than "vulnerabilities" in that
    # phrasing, so without this rule the same 1,829 mints under two
    # families in two docs and never aligns.
    if re.match(r"\s+(?:previously\s+)?(?:disclosed\s+)?(?:CVEs?|vulnerabilit\w*)",
                sentence[num["end"]:num["end"] + 40]):
        return "vulnerabilities"
    # v1.8.8 r2 Region 0 (index points): a number immediately followed
    # by "points" where the sentence names a rating index
    # ("Artificial Analysis gives it 43 points", "43 points on its
    # index") is a score on that index — the AA Index never minted
    # at all (run-17 gap 6). "points" alone is not a cue (a "talking
    # points" count is not a score), so the index name is required.
    if re.match(r"\s+points?\b", sentence[num["end"]:num["end"] + 10]):
        clause_a, clause_b = _generic_clause_span(sentence, num["start"], num["end"])
        clause_text = sentence[clause_a:clause_b]
        if "artificial analysis" in sentence.lower() or \
                re.search(r"\bindex\b", clause_text, re.I):
            return "score"
    # v1.8.9 (run-20 gap 10): a board/ranking score — "Arena's
    # November 18 board moved Neon High to third overall at 1,333,
    # three points behind Opus 5.5 Max" — a bare integer in a
    # sentence naming a board (arena/board/leaderboard) with a rank
    # cue (overall/ranked/third/second/first/place) is a score on
    # that board. The value floor (>= 100) keeps small counts out
    # ("ranked third with 5 wins" is not a board score). This only
    # MINTS the revised figure — it does not mark it as a revision:
    # 1,333 aligns with 1,336 inside the large-count tolerance, so
    # the revision itself still needs a variant/revision marker
    # (a design decision, not an extraction fix).
    if num.get("unit") == "count" and float(num["value"]) == int(float(num["value"])) \
            and float(num["value"]) >= 100:
        # A number that already carries its own count noun ("4,200
        # agent sessions", "3,885 votes") is that count, not a board
        # score — the board rule only fires for a bare figure ("at
        # 1,333, three points behind"). "points" is deliberately not
        # in the list: a board score stated in points ("a score of
        # 1,333 points") is still a score.
        _near = sentence[max(0, num["start"] - 25):num["end"] + 25]
        if not re.search(r"\b(?:sessions?|votes?|tasks?|agents?|attempts?|questions?|tests?|runs?|examples?|items?|cases?|evals?)\b",
                         _near, re.I) and \
                re.search(r"\b(?:arena|board|leaderboard)\b", sentence, re.I) and \
                re.search(r"\b(?:overall|ranked?|third|second|first|place[ds]?)\b", sentence, re.I):
            return "score"
    # v1.8.7 decimal guard: a non-integer bare decimal (0.838, 61.82)
    # is a measurement, never a count of a count-noun family — a
    # version fragment or a score must not read as a task count.
    # "sessions" is count-only: a percentage never takes it.
    raw = num.get("raw", "")
    is_bare_decimal = (num.get("unit") == "count" and "." in str(raw)
                       and float(num["value"]) != int(num["value"]))
    is_percent = num.get("unit") == "percent"
    # v1.8.8 Region 0.5 (benchmark score): a percentage whose own
    # clause names a benchmark is a score on that benchmark — the
    # nearest noun is the denominator, not the family ("identified
    # 89.6% of vulnerabilities in its internal CVE Rediscovery
    # evaluation" is a CVE Rediscovery score, not a vulnerabilities
    # count). A rate or derived cue adjacent to the number ("30%
    # faster", "a 51% relative improvement", "16 percentage points")
    # still wins: that is a speed claim, a relative improvement, or
    # a gap — not a score. Clause-scoped, not sentence-scoped: a benchmark named in another clause of the
    # same sentence is a different result ("about 55% fewer blocks
    # ... its ProgramBench result" — the 55% is not a ProgramBench
    # score). Percentages only: a bare count in a benchmark sentence
    # is still a count.
    if is_percent:
        clause_a, clause_b = _generic_clause_span(sentence, num["start"], num["end"])
        clause_text = sentence[clause_a:clause_b]
        if _generic_benchmark_phrase(clause_text) or _generic_benchmark(clause_text, num["start"] - clause_a):
            near = sentence[max(0, num["start"] - 20):num["end"] + 20]
            # The guard checks cue stems, not full phrases: the
            # 20-char window truncates "relative improvement" to
            # "relative improvemen", so the full phrase never matches.
            # A stem is enough — the guard only vetoes the override,
            # the ordinary regions still decide the family.
            # v1.8.9 (run-20 gap 8): a cost word vetoes it too — a
            # "32% lower cost per task" in a benchmark-naming clause
            # is a cost delta, not a score on that benchmark.
            # Gaps build 2026-12-08 (run-39 gap 12b): "lower" /
            # "higher" veto it as well — a percent followed by a
            # comparative direction word is a relative change, not a
            # score on the named benchmark ("35% lower than
            # ElevenLabs Scribe v3" used to mint as an ElevenLabs
            # score of 35.0). The comparative-percent fallback below
            # then keys it as a relative improvement.
            if not re.search(r"\b(?:faster|slower|lower|higher|recall|relative|percentage|cost|price|cheaper|complet\w*|refus\w*)\b", near, re.I):
                return "score"
        # v1.8.8 r2: a benchmark lead-in ("- On Last Secure Code
        # Bench, function-level pass rate rose from 22.0% to 31.8%",
        # "...; on Terminal-Bench 2.0, 59.3 against 52.5") owns the
        # percentages in the clause it introduces — the benchmark
        # sits in the preceding clause, not this one, so the
        # clause-scoped check above misses it. Only a lead-in counts
        # (On/For/In + benchmark, no verb): a complete earlier
        # statement ("HLE was 51.7%") never owns a later percentage.
        # The check is on the IMMEDIATELY preceding clause, not the
        # sentence start — a sentence can open on one benchmark and
        # hand the next clause to another ("On SWE-bench Verified,
        # ...; on Terminal-Bench 2.0, 59.3").
        prev_a, prev_b = _generic_prev_clause_span(sentence, clause_a)
        prev = sentence[prev_a:prev_b] if prev_a is not None else ""
        if prev and re.match(r"\s*[-•*]?\s*(?:On|For|In)\b", prev, re.I) and \
                _generic_benchmark_phrase(prev):
            near = sentence[max(0, num["start"] - 20):num["end"] + 20]
            # Gaps build 2026-12-08 (run-39 gap 12b): same
            # "lower"/"higher" veto as the clause-scoped check above
            # — a comparative percent is a relative change, not a
            # score on the lead-in benchmark.
            if not re.search(r"\b(?:faster|slower|lower|higher|recall|relative|percentage|cost|price|cheaper|complet\w*|refus\w*)\b", near, re.I):
                return "score"
        # v1.8.9 (run-20 gap 4): the harness pair — "On SWE-sweep,
        # it already leads on the mini-SWE harness (12.8%) and more
        # than triples to a state-of-the-art 39.0% in Google
        # Antigravity": the 39.0% sits two clauses past the
        # benchmark lead-in, so the clause-scoped check and the
        # immediately-preceding-clause lead-in both miss it, and the
        # number never mints at all. When the sentence names exactly
        # one benchmark before the number and the number's own clause
        # names none, the number is a score on that benchmark — the
        # same exactly-one rule the benchmark-field fallback uses
        # below. The derived-claim guard still vetoes it ("55%
        # fewer blocks ... ProgramBench" keeps its own family; a
        # cost delta in a benchmark sentence — "costs fell 15%" —
        # keeps its cost family), and two named benchmarks stay
        # ambiguous. One more guard (v1.8.8 r2 pinned design): the
        # number's own clause must not contain a fresh "from X% to
        # Y%" range — that clause states its own metric ("the rate
        # of passing all three granularities rose from 8% to 14.7%"),
        # and a lead-in that owned it would also own unrelated
        # later metrics. The harness case has no from-to pair
        # ("more than triples to a state-of-the-art 39.0%"), so it
        # still fires there.
        if len(_span_bench_slugs(sentence[:num["start"]])) == 1 and \
                not re.search(r"\bfrom\s+[\d.,]+\s*%\s+to\s+[\d.,]+\s*%",
                              clause_text, re.I):
            near = sentence[max(0, num["start"] - 20):num["end"] + 20]
            # Gaps build 2026-12-08 (run-39 gap 12b): same
            # "lower"/"higher" veto as the clause-scoped check above.
            if not re.search(r"\b(?:faster|slower|lower|higher|recall|relative|percentage|cost|price|cheaper|complet\w*|refus\w*)\b",
                            near, re.I):
                return "score"
        # Gaps build 2026-12-10 (Fix 1 follow-on): a percent stated
        # as "<System> at <value>%" is a score on that system —
        # "ElevenLabs Scribe v3 at 5.38%", "Mistral's Voxtral Mini
        # Transcribe 3 at 5.31%". The system name is a CamelCase
        # token, a capitalized word with a version number, or a
        # multi-word proper name (two or more capitalized words) in
        # the ~35 chars before "at" — a bare vendor ("Google at 5%")
        # or plain prose ("arrived at 5%") does not fire it. A
        # comparative direction word after the number vetoes it (a
        # delta, not a score), same veto as the benchmark-lead-in
        # rules — and an explicit metric word in the near window
        # ("WER", "latency", "perplexity") vetoes it too, so a
        # "Nano at 5.22% WER" still mints as a WER through the
        # ordinary cue scan. Without this, stoplisting ElevenLabs
        # as a vendor (not a benchmark) un-mints both figures
        # entirely — the harness rule above was their only minting
        # path, and the ordinary cue scan finds no cue in the
        # sentence. The benchmark field stays empty for these (a
        # vendor is not a benchmark); the family is the score.
        # Residual risk, documented: a place name in the same shape
        # ("New York at 5%") would read as a score — the rule keys
        # on the shape, like the harness rule it extends.
        if re.search(r"\bat\s*$", sentence[max(0, num["start"] - 4):num["start"]]):
            _before_at = sentence[max(0, num["start"] - 35):max(0, num["start"] - 3)]
            _cap_words = re.findall(r"\b[A-Z][A-Za-z]*\b", _before_at)
            if len(_cap_words) >= 2 or re.search(
                    r"\b[A-Z][a-z]+\s+v?\d", _before_at):
                near = sentence[max(0, num["start"] - 20):num["end"] + 20]
                if not re.search(r"\b(?:faster|slower|lower|higher|recall|relative|percentage|cost|price|cheaper|complet\w*|refus\w*|wer|word error rates?|latenc\w*|perplexity)\b",
                                near, re.I):
                    return "score"
    # v1.8.9 (run-20 gap 12): a number immediately followed by a
    # plural count noun names a count OF that noun ("Neon's four
    # levels" is a count of levels, not a token figure — the
    # sentence's "token spend" cue used to claim it as tokens, so it
    # pooled with "512K tokens of context" and "1,048,576 tokens"
    # into one false alignment). Only when the noun is not itself a
    # known metric family ("two tasks" is already tasks by the
    # ordinary cues); gap/scale nouns ("points", "times", "percent")
    # and hyphenated modifiers ("five-hour" — no space + noun after
    # the word) never fire it. WORD numbers only: a digit followed by
    # a plural verb ("31.4% matches", "52.6% differ") is not a count
    # of anything — the rule as first written fired on those and
    # minted family "matches", breaking the bare-fragment row test.
    _after_noun = re.match(r"\s+([A-Za-z]+)", sentence[num["end"]:num["end"] + 20])
    # Gaps build 2026-12-06 (G9b, Dec 6 run 37): a digit directly
    # followed by "simulation(s)" is a simulation count ("trained on
    # 40,000 simulations"). Digits fire for this one noun only — the
    # general digit rule stays closed, because a digit followed by a
    # plural verb ("31.4% matches") is not a count of anything. A
    # hyphenated modifier ("219 core-hours per simulation") does not
    # fire it: the word after the number is "core", not "simulation".
    # An adjective between number and noun ("64 saved simulations")
    # still does not mint — same limitation as the magnitude loop.
    if _after_noun and _after_noun.group(1).lower() in ("simulation", "simulations"):
        return "simulations"
    if _after_noun and not re.search(r"\d", str(num.get("raw", ""))):
        _noun = _after_noun.group(1).lower()
        # A plural ends in a single "s" — "pass"/"class"/"stress"
        # end in "ss" and are not counts of anything.
        if _noun.endswith("s") and not _noun.endswith("ss") \
                and _noun not in ("points", "times", "percent"):
            _known = {fam for _, fam in _GENERIC_METRIC_CUES} | _GENERIC_COUNT_NOUN_FAMILIES
            if _noun not in _known and _noun.rstrip("s") not in _known:
                return _noun
    # RC11 (run-30 gap 3): the same count, stated in digits behind a
    # "model" qualifier — "ranked fifth among the 23 model
    # configurations evaluated" is a count of configurations, not a
    # score of 23.0. Digits only fire here (never a bare plural
    # verb: "31.4% matches" stays out), and only for a short list of
    # count nouns after "model".
    if _after_noun and _after_noun.group(1).lower() == "model":
        _second = re.match(r"\s+([A-Za-z]+)",
                           sentence[num["end"] + _after_noun.end():num["end"] + 40])
        if _second and _second.group(1).lower() in (
                "configurations", "variants", "systems", "models",
                "versions", "devices", "units"):
            return _second.group(1).lower()
    # v1.8.9 (run-20 gap 8): a relative cost-per-unit delta ("32%
    # lower cost per task", "36%+ less per task", "25% cheaper per
    # token") keys on metric=cost regardless of other cues in the
    # sentence — the "per task"/"per token" cue used to claim it as
    # tasks/tokens, so the same 32% minted three ways and never
    # compared. A direction word right after the number (allowing a
    # "+" suffix, "36%+ less") plus a cost word and a per-unit phrase
    # in the clause.
    if is_percent:
        _rel_after = sentence[num["end"]:num["end"] + 12]
        if re.match(r"\s*[+−-]?\s*(?:less|more|fewer|higher|lower|above|below|cheaper|costlier|greater|smaller|faster|slower|better|worse)\b",
                    _rel_after, re.I):
            _ca, _cb = _generic_clause_span(sentence, num["start"], num["end"])
            _clause = sentence[_ca:_cb]
            if re.search(r"\b(?:costs?|costing|cheaper|price)\b", _clause, re.I) and \
                    re.search(r"\bper\s+(?:\w+\s+){0,2}(?:task|token|run|test|million)\b", _clause, re.I):
                return "cost"
    cues = []
    for rx, family in _GENERIC_METRIC_CUES:
        if refrain and family == "exploits":
            continue
        if is_bare_decimal and family in _GENERIC_COUNT_NOUN_FAMILIES:
            continue
        if is_percent and family == "sessions":
            continue
        # v1.8.10 (RC10, run-25 gap 8): a "score" cue (score/scored/
        # achieved/reached/performance) never claims a billion-scale
        # magnitude — "the 750-billion-parameter model reaches
        # performance comparable..." is a parameter count, not a score.
        # Scores are measurements, not magnitudes; 1e6 is far above
        # any real score (board scores run to the thousands).
        # Subject-attribution build 2026-12-08: "word error rate" is
        # a score for this guard (it was "score" before the split).
        if family in _SCORE_FAMILIES and float(num["value"]) >= 1e6:
            continue
        for m in rx.finditer(sentence):
            # Gaps build 2026-12-10 (run-41 gap 3): the count-noun
            # families (agents / models / seats / connectors /
            # users) are COUNTS, not the product name — "18.3% since
            # the agent's Oct. 8 close", "20 partner plugins launch
            # with the agent", "The model is 35% lower", "Opus 5
            # agents ran 128 dreaming sessions" and "Scout agents
            # identified 5,034 audit targets" all used to mint as
            # agents/models claims because the word sat anywhere in
            # the sentence. Two guards, not a distance ban (a ban
            # broke genuine counts: "more than 200 foundation
            # models", "300 MCP connectors", "daily active users
            # are now up over 60%"):
            # (a) a comparative percent never takes a count noun —
            # "35% lower", "9% lower", "18.3% since ..." are a
            # relative change or a stock move, not a count.
            # (b) the FIRST count noun after the number is what the
            # number counts — when it is a different noun ("128
            # dreaming sessions", "25 evaluation questions", "5,034
            # audit targets", "2,308 candidate findings", "10 new
            # exploitation techniques", "20 partner plugins"), a
            # distant count-noun cue must not claim the number.
            # Modifiers and acronyms between the number and its own
            # noun ("foundation models", "MCP connectors", "Fable
            # 5.2 agents") do not block it.
            if family in ("agents", "models", "seats", "connectors", "users"):
                if is_percent and re.match(
                        r"\s*(?:since|lower|higher|rise|rose|risen|drop|dropped|"
                        r"fall|fell|fallen|increase|increased|decrease|decreased|"
                        r"growth|grew|up|down)\b",
                        sentence[num["end"]:num["end"] + 12], re.I):
                    continue
                _own_nouns = {
                    "agents": {"agent", "agents"},
                    "models": {"model", "models"},
                    "seats": {"seat", "seats"},
                    "connectors": {"connector", "connectors"},
                    # "people" is the users cue's own alias
                    # (the cue is \busers?\b|\bpeople\b) — "1
                    # billion people using our Gemini app" counts
                    # users, so "people" must not block the cue.
                    "users": {"user", "users", "person", "people"},
                }[family]
                _skip = False
                # Four words, not three: "six long-form English
                # datasets" splits the hyphen, so "datasets" is the
                # fourth word after the number.
                for _w in re.findall(
                        r"[A-Za-z]+", sentence[num["end"]:num["end"] + 32])[:4]:
                    _lw = _w.lower()
                    if _lw in _GENERIC_COUNT_NOUN_SKIP_SET:
                        if _lw not in _own_nouns:
                            _skip = True
                        break
                if _skip:
                    continue
                # (c) A percent is never a count of a noun that
                # only shows up later in the clause — "Only 3.1%
                # reflected incorrect analysis by the model" is a
                # share of findings, not a count of models (Nov 7
                # Linux feed; the strict-adjacency rule had this
                # right). So a percent takes a count-noun cue that
                # sits AFTER it only when it touches the number,
                # or for the agents family when the percent is
                # followed by a preposition naming the measured
                # subject ("67.0% on Loom2Web for a 4B agent").
                # A cue BEFORE the number is governed by (a)/(b)
                # above — "daily active users are now up over 60%"
                # is a genuine users figure.
                if is_percent and m.start() >= num["end"]:
                    _gap = sentence[num["end"]:m.start()].strip()
                    _touching = (not _gap) or bool(
                        re.fullmatch(_MODEL_TOKEN_RE.pattern, _gap))
                    if not _touching and not (
                            family == "agents" and re.match(
                                r"\s+(?:on|in|at|for|with|of|by|from|to|per|vs|versus)\b",
                                sentence[num["end"]:num["end"] + 12], re.I)):
                        continue
            cues.append((m.start(), m.end(), family))
    if not cues:
        # Gaps build 2026-12-06 (G6b, Dec 6 run 37): a percent followed
        # by "lower"/"higher" with no named metric is a relative
        # improvement ("its errors are 14% lower than the best
        # baseline"). This is a FALLBACK, not a cue — a cue version
        # stole the family from named metrics ("9% lower peak memory"
        # must stay memory, with the rel marker the key already
        # carries). The cue search above runs first; only a number
        # nothing claimed reaches here.
        # Gaps build 2026-12-10 (run-41 gap 2): the direction words
        # are the whole comparative set, not just lower/higher —
        # "35%+ rise in code submissions", "30% drop in review
        # time", "50% up year over year" are relative improvements
        # too. The optional "+"/"-" before the word covers "35%+".
        if is_percent and re.match(
                r"\s*[+−-]?\s*(?:lower|higher|rise|rose|risen|drop|dropped|"
                r"fall|fell|fallen|increase|increased|decrease|decreased|"
                r"growth|grew|up|down)\b",
                sentence[num["end"]:num["end"] + 12], re.I):
            return "relative improvement"
        # Gaps build 2026-12-10 (run-41 gap 2): a percent of a named
        # population with no other metric is a share — "nearly 90%
        # of the Fortune 100 uses Gemini". The population is a
        # capitalized phrase ("the Fortune 100"); lowercase
        # populations are owned by their own cues ("60% of users"
        # is users). Same fallback discipline as above: only a
        # number nothing claimed reaches here.
        if is_percent and re.match(
                r"\s*of\s+(?:the\s+)?[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,2}\b",
                sentence[num["end"]:num["end"] + 30]):
            return "share"
        return None

    def _edge_dist(cs: int, ce: int, n: Dict) -> int:
        if ce <= n["start"]:
            return n["start"] - ce
        if cs >= n["end"]:
            return cs - n["end"]
        return 0

    def _claimed_by_other(cs: int, ce: int) -> bool:
        """True when another number in this sentence is strictly
        nearer to the cue than the number being scored — the cue
        belongs to that number, not this one. (\"23% faster with 9%\":
        \"faster\" belongs to the 23%; \"completed 95%\": \"completed\"
        belongs to the 95% it directly precedes.) A before-cue in a
        different clause than the number belongs to that clause's
        number ("43 had staging patches, and 299 were being
        reported" — "patches" is the 43's, not the 299's)."""
        if ce <= num["start"] and not (clause_a <= cs < clause_b):
            return True
        mine = _edge_dist(cs, ce, num)
        for n in numbers:
            if n is num:
                continue
            if _edge_dist(cs, ce, n) < mine:
                return True
        return False

    def _between_has_number(a: int, b: int) -> bool:
        return any(n["start"] >= a and n["end"] <= b for n in numbers
                   if n is not num)

    clause_a, clause_b = _generic_clause_span(sentence, num["start"], num["end"])

    # Region 1: the nearest cue within 20 chars, in the number's own
    # clause first (the clause scope uses a wider limit, 60: the clause
    # bounds the search, so a cue 29 chars out in the number's own
    # clause ("81 novel high-severity Firefox issues") is still that
    # number's). A cue in another clause — \"candidate patches;
    # 81 novel issues\" — belongs to its own clause's number, not to
    # a number across the semicolon), then the whole sentence.
    for scope_a, scope_b, limit in ((clause_a, clause_b, 60), (0, len(sentence), 20)):
        best_before = None  # (effective_dist, family)
        best_after = None
        for cs, ce, family in cues:
            if not (scope_a <= cs < scope_b):
                continue
            if _claimed_by_other(cs, ce):
                continue
            if ce <= num["start"]:
                if _between_has_number(ce, num["start"]):
                    continue
                dist = (num["start"] - ce) * 2
                if dist <= limit and (best_before is None or dist < best_before[0]):
                    best_before = (dist, family)
            elif cs >= num["end"]:
                dist = cs - num["end"]
                if dist <= limit and (best_after is None or dist < best_after[0]):
                    best_after = (dist, family)
            else:
                # The cue's span wraps the number ("reported 304 ... to
                # maintainers") — adjacent, dist 0.
                if best_before is None or 0 < best_before[0]:
                    best_before = (0, family)
        if best_before and best_after:
            if abs(best_before[0] - best_after[0]) <= 2:
                if best_before[1] in _GENERIC_VERB_DRIVEN_FAMILIES:
                    return best_before[1]
                return best_after[1] if best_after[0] < best_before[0] else best_before[1]
            return best_before[1] if best_before[0] < best_after[0] else best_after[1]
        if best_before:
            return best_before[1]
        if best_after:
            return best_after[1]
    # Region 2: baseline inheritance, skipping derived families.
    # v1.8.7 pair inheritance: a "from X to Y" range ("13% to 48%",
    # "54% to 61%") and an "A and B" pair ("0.655 and 0.838",
    # "87% vs 73%") hand the metric to the second number — the two
    # numbers are one measurement, not two unrelated figures. The
    # separator between them must be ONLY the separator word ("and",
    # "to", "vs", ","); anything else is a different construction.
    # "to" counts only when the previous number is introduced by
    # "from" ("from 13% to 48%") — a bare "to" elsewhere ("scored
    # 49.1% to 32.4%") is not a range marker.
    prev = None
    for n in numbers:
        if n["end"] <= num["start"] and (prev is None or n["end"] > prev["end"]):
            prev = n
    while prev is not None:
        between = sentence[prev["end"]:num["start"]]
        between_stripped = between.strip().lower().rstrip(".")
        is_pair = between_stripped in ("and", "to", "vs", ",")
        if is_pair and between_stripped == "to":
            before_prev = sentence[max(0, prev["start"] - 12):prev["start"]]
            is_pair = bool(re.search(r"\bfrom\s*$", before_prev, re.I))
        if _GENERIC_COMPARISON_MARKER_RE.search(between) or is_pair:
            if (sent_idx, prev["start"]) in _seen:
                break
            family = _generic_metric(sentences, sent_idx, prev, numbers,
                                     _seen | {(sent_idx, num["start"])})
            if family and family not in _GENERIC_DERIVED_FAMILIES:
                return family
            if family:
                # Gaps build 2026-12-08 (run-39 gap 12b): the walk-back
                # below assumes the second number in the pair is a new
                # VALUE of the base metric — but when this number is
                # itself followed by "lower"/"higher" it is a second
                # DELTA, not a value ("38% lower than ElevenLabs
                # Scribe v3 and 35% lower than OpenAI Whisper
                # large-v3" — the 35% used to inherit the 13.26% WER's
                # "score" through the walk-back and mint as an
                # ElevenLabs score of 35.0). A comparative percent is
                # a relative improvement by the same rule the fallback
                # at the end of this function applies.
                if is_percent and re.match(
                        r"\s*[+−-]?\s*(?:lower|higher|rise|rose|risen|drop|dropped|"
                        r"fall|fell|fallen|increase|increased|decrease|decreased|"
                        r"growth|grew|up|down)\b",
                        sentence[num["end"]:num["end"] + 12], re.I):
                    return "relative improvement"
                # Derived family: walk back to the value number behind it.
                earlier = None
                for n in numbers:
                    if n["end"] <= prev["start"] and (earlier is None or n["end"] > earlier["end"]):
                        earlier = n
                prev = earlier
                continue
        # Gaps build 2026-12-06 (G6b): a parallel comparative — "2.7
        # percent more accurate on displacement and 4.8 percent on
        # plastic strain" — the second percent inherits the first's
        # metric ("more accurate" between them). Percents only: a
        # following COUNT ("more accurate and uses 40 tokens") must
        # never inherit a score family, so the marker alone is not
        # enough — the number itself has to be a percent.
        if is_percent and re.search(r"\bmore\s+accurat\w*\b", between, re.I):
            if (sent_idx, prev["start"]) in _seen:
                break
            family = _generic_metric(sentences, sent_idx, prev, numbers,
                                     _seen | {(sent_idx, num["start"])})
            if family and family not in _GENERIC_DERIVED_FAMILIES:
                return family
        break
    # Region 3: same clause first, then the whole sentence. Claiming
    # applies to BEFORE-cues only (a \"vulnerabilities\" cue that
    # belongs to a 1,724 must not leak into a neighbouring 74.7%).
    # An AFTER-cue before the next number is the scored number's own
    # list noun (\"26 auth, ..., cache modules, 16 ...\" — \"modules\"
    # is the 26's even though the 16 sits nearer), so claiming does
    # not apply to it.
    clause_a, clause_b = _generic_clause_span(sentence, num["start"], num["end"])
    next_start = len(sentence)
    for n in numbers:
        if n["start"] >= num["end"] and n["start"] < next_start:
            next_start = n["start"]
    for scope_a, scope_b in ((clause_a, clause_b), (0, len(sentence))):
        best = None
        for cs, ce, family in cues:
            if not (scope_a <= cs < scope_b):
                continue
            if ce <= num["start"]:
                if _claimed_by_other(cs, ce):
                    continue
                if _between_has_number(ce, num["start"]):
                    continue
                dist = num["start"] - ce
            elif cs >= num["end"] and cs < next_start:
                dist = cs - num["end"]
            elif cs < num["start"] and ce > num["end"]:
                # The cue's span genuinely wraps the number — adjacent.
                if _claimed_by_other(cs, ce):
                    continue
                dist = 0
            else:
                continue
            if dist <= 60 and (best is None or dist < best[0]):
                best = (dist, family)
        if best:
            return best[1]
    # v1.8.7 backward pair inheritance: when the number has no metric
    # of its own, a following number in the same "A and B" / "A to B"
    # pair hands its metric BACK ("0.655 and 0.838 mean rewards" —
    # the cue sits after the pair, nearer the 0.838, but both numbers
    # are the same measurement). Recursion guard: never resolve a
    # number already on the resolution path.
    next_num = None
    for n in numbers:
        if n["start"] >= num["end"] and (next_num is None or n["start"] < next_num["start"]):
            next_num = n
    if next_num is not None and (sent_idx, next_num["start"]) not in _seen:
        between = sentence[num["end"]:next_num["start"]]
        if between.strip().lower().rstrip(".") in ("and", "to", "vs", ","):
            family = _generic_metric(sentences, sent_idx, next_num, numbers,
                                     _seen | {(sent_idx, num["start"])})
            if family and family not in _GENERIC_DERIVED_FAMILIES:
                return family
    # Region 4: a production verb precedes the number in the same
    # clause — the bare count inherits the previous sentence's most
    # recently mentioned figure's metric.
    if sent_idx > 0:
        before_in_clause = sentence[clause_a:num["start"]]
        if _GENERIC_PRODUCTION_VERB_RE.search(before_in_clause[-25:]):
            prev_numbers = _generic_numbers_in(sentences[sent_idx - 1])
            if prev_numbers:
                return _generic_metric(sentences, sent_idx - 1, prev_numbers[-1], prev_numbers,
                                      _seen | {(sent_idx, num["start"])})
    # Gaps build 2026-12-06 (G6b): same comparative-percent fallback
    # as above, for a sentence where cues exist but none claimed this
    # number. Gaps build 2026-12-10: the whole comparative word set
    # ("35%+ rise", "30% drop", "50% up year over year"), with the
    # optional "+"/"-" before the word.
    if is_percent and re.match(
            r"\s*[+−-]?\s*(?:lower|higher|rise|rose|risen|drop|dropped|"
            r"fall|fell|fallen|increase|increased|decrease|decreased|"
            r"growth|grew|up|down)\b",
            sentence[num["end"]:num["end"] + 12], re.I):
        return "relative improvement"
    # Gaps build 2026-12-10 (run-41 gap 2): the share fallback, for
    # a sentence where cues exist but none claimed this number —
    # "nearly 90% of the Fortune 100 uses Gemini, and ... we have
    # sold more than 100 million seats" — the "seats" cue is in the
    # sentence but too far from the 90% to claim it, so the percent
    # never minted at all. Same pattern as the `if not cues:` share
    # fallback above; a percent of a named capitalized population
    # with no other metric is a share.
    if is_percent and re.match(
            r"\s*of\s+(?:the\s+)?[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,2}\b",
            sentence[num["end"]:num["end"] + 30]):
        return "share"
    return None


def _generic_clause_span(sentence: str, start: int, end: int) -> Tuple[int, int]:
    """The (start, end) span of the comma/and clause containing a position."""
    parts = []
    last = 0
    for m in _GENERIC_CLAUSE_SPLIT_RE.finditer(sentence):
        parts.append((last, m.start()))
        last = m.end()
    parts.append((last, len(sentence)))
    for a, b in parts:
        if a <= start < b:
            return (a, b)
    return (0, len(sentence))


def _generic_prev_clause_span(sentence: str, clause_a: int) -> Tuple[Optional[int], Optional[int]]:
    """The (start, end) span of the comma/and clause before the clause
    starting at clause_a, or (None, None) when there is none."""
    parts = []
    last = 0
    for m in _GENERIC_CLAUSE_SPLIT_RE.finditer(sentence):
        parts.append((last, m.start()))
        last = m.end()
    parts.append((last, len(sentence)))
    for i, (a, b) in enumerate(parts):
        if a == clause_a and i > 0:
            return parts[i - 1]
    return (None, None)


def _generic_clause(sentence: str, start: int, end: int) -> str:
    """The comma/and clause containing a position (cue scoping)."""
    a, b = _generic_clause_span(sentence, start, end)
    return sentence[a:b]


def _generic_context_numbers(sentence: str, num: Dict) -> Tuple[str, str]:
    """Hyphenated/attached context numbers in the claim's clause
    (30-node, 200-turn): part of the identity, so a 30-node/200-turn
    run is not the same claim as a bare run. Returns (key part,
    display)."""
    clause = _generic_clause(sentence, num["start"], num["end"])
    found: Dict[str, str] = {}
    for m in _GENERIC_CTX_NUM_RE.finditer(clause):
        unit = m.group(2).lower()
        plural = unit if unit.endswith("s") else unit + "s"
        found[plural] = m.group(1)
    key = ";".join(f"{k}={found[k]}" for k in sorted(found))
    display = "; ".join(f"{found[k]}-{k[:-1]}" for k in sorted(found))
    return key, display


def _generic_denominator(sentence: str, num_end: int,
                         numbers: List[Dict] = None) -> str:
    """The denominator after a number ("of tests", "per LPE exploit"),
    from the ~40 chars after it. The window stops at the next number:
    a "per" phrase that belongs to a later amount in the same
    sentence ("$1,213,430 ... $1,279 per LPE exploit") must not be
    read as this amount's denominator. Recorded on every claim; only
    a per-unit denominator on a cost claim enters the identity key."""
    # v1.8.7 fraction rule: "41 of 57 facts" mints the numerator with
    # denominator "of 57 facts" — the denominator is the claim's
    # context, and the compare loop's value-set handling keeps the
    # 41s and the 57s as separate aligned groups. The fraction check
    # runs on the untruncated window: the next number IS the
    # denominator's number, so truncating at it would cut the match.
    wide = sentence[num_end:num_end + 45]
    fm = re.match(r"\s*of\s+(\d+(?:\.\d+)?\s+[A-Za-z][\w\-]{0,20})", wide)
    if fm:
        return f"of {fm.group(1).strip()}"
    limit = num_end + 45
    if numbers:
        for n in numbers:
            if n["start"] >= num_end and n["start"] < limit:
                limit = n["start"]
                break
    window = sentence[num_end:limit]
    # Gaps build 2026-12-06 (G5): a hedge word is not a denominator.
    # The first "per/of" match in the window may lead with a qualifier
    # ("for a total of roughly 56 billion" — "of roughly"), so take
    # the first match whose first word is a genuine denominator noun.
    for m in _GENERIC_DENOM_RE.finditer(window):
        if m.group(1).split()[0].lower() in _DENOM_HEDGE_WORDS:
            continue
        return m.group(0).strip()
    return ""


def _generic_qualifier(sentence: str, num_start: int) -> str:
    """The qualifier nearest before a number ("about", "up to", "~"),
    from the ~30 chars before it. Recorded, never silently dropped:
    an "up to" ceiling and an "about" approximation change what a
    value means when compared."""
    window = sentence[max(0, num_start - 30):num_start]
    return _qualifier_from_window(window, sentence, num_start)


# Number words that count as "another number" for the qualifier
# attachment rule below ("more than five times the 166" — the "five"
# is a number, so "more than" governs it, not the 166).
_GENERIC_NUMBER_WORDS_SET = frozenset(
    "one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
    "twenty thirty forty fifty sixty seventy eighty ninety hundred "
    "thousand million billion trillion".split())


def _qualifier_from_window(window: str, sentence: str, num_start: int) -> str:
    """Pick the qualifier that actually governs this number.

    v1.8.10b-first-party-rc10c (item 1, F4/F5 root cause): the old
    rule took the nearest qualifier word in the 30-char window
    regardless of what it modified, and the RC10 threshold-vs-point
    diversion then routed identical-value groups to clarification.
    Two misattributions, both fixed here:

    - A qualifier only attaches when no other number intervenes
      between it and this number ("more than five times the 166" —
      the "more than" governs "five times", not the 166, so the 166
      is a point value, not a floor). Matches are scanned last to
      first; the first with a number-free gap wins.
    - "over" / "just over" before a count followed by a duration
      noun is temporal, not a floor ("dreamed over 128 sessions"
      means during 128 sessions, not more than 128). "over 90%"
      and "over 100 vulnerabilities" stay floors — no duration
      noun follows the number.
    """
    found = list(_GENERIC_QUALIFIER_RE.finditer(window))
    if not found:
        return ""
    _num_word_re = (
        r"\d|\b(?:" + "|".join(sorted(_GENERIC_NUMBER_WORDS_SET)) + r")\b")
    for m in reversed(found):
        _between = window[m.end():]
        if re.search(_num_word_re, _between, re.I):
            continue
        q = m.group(0).lower().strip()
        if q in ("over", "just over"):
            _after = sentence[num_start:num_start + 40]
            if re.search(
                    r"^\s*[\d,]*\.?\d*\s+(?:[A-Za-z]+\s+){0,2}?"
                    r"(?:sessions|days|weeks|hours|minutes|seconds|months|years|"
                    r"runs|attempts|trials|iterations|rounds|questions|tasks|"
                    r"examples)\b", _after, re.I):
                continue
        return "approximately" if q == "~" else q
    return ""


def _generic_name_spans(s: str):
    """Recognized benchmark name spans in a string, position order:
    CamelCase tokens (org-stoplist filtered) plus phrase-list hits
    (FCL canonicalized to BFCL, as in _generic_benchmark_phrase)."""
    spans = []
    for m in _GENERIC_CAMEL_RE.finditer(s):
        if m.group(0).lower() in _GENERIC_BENCH_ORG_STOPLIST:
            continue
        spans.append((m.start(), m.end(), m.group(0)))
    for m in _GENERIC_BENCHMARK_PHRASE_RE.finditer(s):
        hit = m.group(0)
        canonical = ""
        for p in _GENERIC_BENCHMARK_PHRASES:
            if p.lower() == hit.lower():
                canonical = p
                break
        # RC11 (run-28 gap 2): FCL is BFCL's short name — the same
        # canonicalization _generic_benchmark_phrase applies, so
        # the primary's "FCL v4: 73.28" keys as bench=bfcl, not
        # bench=fcl, and meets the other docs' BFCL claims.
        if canonical == "FCL":
            canonical = "BFCL"
        spans.append((m.start(), m.end(), canonical or hit))
    # Position order: the attachment scan below breaks at 40 chars.
    return sorted(spans)


def _generic_after_clause(sentence: str, num_start: int) -> str:
    """The bounded text after a number for attachment scans: 60
    chars, cut at a clause boundary (";"), at a list marker
    (",|;|and + digit"), and at a closing paren when the number
    sits inside one."""
    after = sentence[num_start:num_start + 60].split(";")[0]
    # RC11 (run-28 gap 2): the attachment must not cross into the
    # next list item — "31.67 on HMMT ..., and 28.03 on GraphWalks"
    # attached GraphWalks to 31.67, whose own phrase says HMMT.
    # A comma/semicolon/"and" followed by a number ends this
    # number's phrase. A digit that is not a list item ("n=100")
    # does not end it, so "(n=100) on Terminal-Bench" still
    # attaches.
    _list_m = re.search(r"(?:,|;|\band\b)\s*[$£€]?\d", after)
    if _list_m:
        after = after[:_list_m.start()]
    # (1a) A number inside a parenthetical must not attach to a
    # benchmark named after the closing paren — the name belongs to
    # the next pair, not to this number. "SWE-2.1 roughly doubles
    # SWE-2 on Terminal-Bench 4.1 (24.2 to 50.0) and on FrontierCode
    # 2.0 (24.1 to 41.3)": without this bound the 50.0 (and the
    # 24.2) attached to FrontierCode via the "on FrontierCode"
    # after the paren, although both are Terminal-Bench figures.
    # The bound applies only when the number is inside an open
    # paren and the closing paren is the next paren character —
    # a paren that OPENS after the number is an aside ("50.0 (up
    # from 24.2) on FrontierCode") and does not bound the scan.
    _depth = sentence[:num_start].count("(") - sentence[:num_start].count(")")
    if _depth > 0:
        _close = after.find(")")
        _open = after.find("(")
        if _close != -1 and (_open == -1 or _close < _open):
            after = after[:_close]
    return after


def _generic_own_phrase_unknown_benchmark(sentence: str, num_start: int) -> bool:
    """True when the number's own "on/in/at <Name>" phrase names
    something the benchmark vocabulary does not recognize ("75.3%
    on Online-Mind2Web") — the claim must stay bench-less rather
    than take a farther, familiar label (RC11 maintenance, Dec 3,
    2026; R34 gap 3). "for <Name>" is excluded: it points at an
    owner, not a benchmark, so it never blocks an attachment
    ("DeepSWE 31.5% for Ergo" keeps DeepSWE)."""
    after = _generic_after_clause(sentence, num_start)
    _own = re.search(r"\b(?:on|in|at)\s+(?:the\s+)?([A-Z][A-Za-z0-9._-]*)", after)
    if not _own:
        return False
    return not any(s == _own.start(1) for s, _, _ in _generic_name_spans(after))


def _generic_benchmark(sentence: str, num_start: int = 0) -> str:
    """The benchmark name nearest the number, excluding org names —
    the benchmark the claim belongs to, when the sentence names one.
    Recorded on the claim and (v1.8.7) part of the identity: two
    scores on different benchmarks are different claims, even for the
    same model. A benchmark named in one doc and unnamed in another
    is the same claim — the compare loop's benchmark merge attaches
    the unnamed side when the values match. The nearest name wins,
    not the first in the sentence: in a long sentence that mentions
    several benchmarks, the first one is arbitrary (\"about 55% fewer
    blocks ... its ProgramBench result\" — the 55% is not a
    ProgramBench score).
    v1.8.9 (run-20 gaps 2b/4/6): hyphenated and all-caps benchmark
    names (\"Terminal-Bench\", \"SWE-sweep\") never match the CamelCase
    pattern, so the resolver fell through to whatever CamelCase token
    sat elsewhere in the sentence — 65.2% on Terminal-Bench 4.1 was
    labeled FrontierCode, SWE-sweep scores were bench-less, and
    clarification labels pooled adjacent benchmarks. Phrase-list
    names now compete on the same distance rule as CamelCase tokens.
    Distance alone is not enough, though: in \"65.2% on
    Terminal-Bench 4.1 and 46.2% at high on FrontierCode 2.0\" the
    nearer name to 46.2% is Terminal-Bench (behind it), while the
    number's own phrase says FrontierCode — so attachment beats
    distance. A name the number's own prepositional phrase points
    to (\"N% on Benchmark\") wins first; then a name the number sits
    in parentheses after (\"Benchmark (N%)\"); then the nearest
    benchmark named BEFORE the number, longest wins a tie
    (\"Terminal-Bench-Science\" over \"Terminal-Bench\") — a benchmark
    named after the number never owns it (v1.8.8 r2 pinned rule)."""
    # (1) Attachment: the number's own "on/in/at/for <Name>" phrase.
    # The phrase must sit in the number's own clause — a ";" ends
    # the clause, so "scores 77.2 against 76.2; on Terminal-Bench
    # 2.0" never reads Terminal-Bench as the 76.2's benchmark
    # (v1.8.8 r2 pinned rule).
    after = _generic_after_clause(sentence, num_start)
    for start, end, name in _generic_name_spans(after):
        if start > 40:
            break
        before_name = after[max(0, start - 15):start]
        if re.search(r"\b(?:on|in|at|for)\s+(?:the\s+)?$", before_name, re.I):
            return name
    # (1b) Immediately after: "the 84.0% RiemannBench result" — the
    # benchmark name directly follows the number in the same clause.
    # A comma, semicolon, or any other token between the number and
    # the name means the name belongs elsewhere, and a model token
    # ("84.0% Fable 5.2") is a measured system, not a benchmark —
    # both fall through to the later tiers.
    m_num = re.match(r"[+-]?\$?[\d,]+(?:\.\d+)?\s*(?:%|bps)?", sentence[num_start:])
    if m_num:
        rest = sentence[num_start + m_num.end():]
        ws = re.match(r"\s+", rest)
        rest2 = rest[ws.end():] if ws else rest
        if rest2 and not _MODEL_TOKEN_RE.match(rest2):
            for start, end, name in _generic_name_spans(rest2):
                if start == 0:
                    return name
    # (2) Parenthesis: "Benchmark (N%)" — the name right before "(".
    before = sentence[max(0, num_start - 60):num_start]
    paren_best = ""
    paren_end = -1
    for start, end, name in _generic_name_spans(before):
        if re.match(r"\s*\(\s*$", before[end:]):
            if end > paren_end or (end == paren_end and len(name) > len(paren_best)):
                paren_end = end
                paren_best = name
    if paren_best:
        return paren_best
    # (2b) Own-phrase unknown-benchmark guard (RC11 maintenance,
    # Dec 3, 2026; R34 gap 3): the number's own "on/in/at <Name>"
    # phrase names something the vocabulary does not recognize
    # ("75.3% on Online-Mind2Web") — do NOT fall back to the nearest
    # known name before the number ("WebVoyager"), which manufactures
    # a mislabel. An unknown benchmark keeps the claim bench-less
    # rather than taking the nearest familiar label. The same guard
    # also gates the two re-attachment fallbacks in claim
    # construction (clause phrase, single-name-before), which would
    # otherwise re-attach the farther name the resolver refused.
    if _generic_own_phrase_unknown_benchmark(sentence, num_start):
        return ""
    # (3) Nearest by distance, longest wins a tie — but ONLY among
    # benchmarks named BEFORE the number (v1.8.8 r2 pinned rule: a
    # benchmark named after a number never owns it — "scores 77.2
    # against 76.2; on Terminal-Bench 2.0" must read the 76.2 as
    # SWE-bench, not Terminal-Bench, even though Terminal-Bench is
    # nearer). The after-the-number route is attachment (tier 1:
    # "N% on Benchmark") and parenthesis (tier 2) only.
    best = ""
    best_dist = 10 ** 9
    best_len = 0
    for start, end, name in _generic_name_spans(sentence):
        if end > num_start:
            continue
        dist = num_start - end
        if dist < best_dist or (dist == best_dist and len(name) > best_len):
            best_dist = dist
            best = name
            best_len = len(name)
    return best if best_dist <= 80 else ""


def _generic_header_org(text: str) -> str:
    """The pipeline feed header's org ("PRIMARY SOURCE — OpenAI"),
    first word, lowercased. The header is the caller's own label for
    who the document is from — the doc-level attribution fallback for
    first-person docs."""
    first_line = text.split("\n", 1)[0]
    m = _GENERIC_HEADER_ORG_RE.match(first_line)
    return m.group(1).lower() if m else ""


def _generic_attribution(sentence: str, doc_attribution: str) -> str:
    """Who the sentence says asserted the figure: a sentence-level
    asserter verb ("OpenAI says 48.5%", "according to OpenAI"), else
    the doc-level attribution (first-person voice + header org), else
    "" — unstated, never guessed. "Deemed"/"classified" deliberately
    excluded: they attribute a classification, not the number."""
    m = _GENERIC_ASSERT_RE.search(sentence)
    if m:
        return m.group(1).lower()
    m = _GENERIC_ACCORDING_RE.search(sentence)
    if m:
        return m.group(1).lower()
    return doc_attribution


def _generic_role(num: Dict) -> str:
    """The claim's role (v1.8.7, Arch gate point 1): what KIND of
    number this is, part of the identity key so two different kinds
    of number never lump. A percentage is a percentage; a currency
    amount is a cost; a size (KB/MB) is a size; a duration is a
    duration; a non-integer bare decimal is a measurement; anything
    else is a task count. (The run-10 false conflict was a
    task_count 128 "cost" against a size 283 "cost" — the role
    separation is what stops that.)"""
    if num.get("unit") == "percent":
        return "percentage"
    if num.get("currency"):
        return "cost"
    if num.get("size"):
        return "size"
    if num.get("duration"):
        return "duration"
    raw = str(num.get("raw", ""))
    if "." in raw and float(num["value"]) != int(num["value"]):
        return "measurement"
    return "task_count"


# v1.8.9 (run-20 gap 14): a stated uncertainty is not a gap — "plus
# or minus 0.94 percentage points" is the published margin on a
# score, not a percentage-point gap between two figures. The
# uncertainty value is the number right after "plus or minus" / "±"
# / "margin of error", or the number in an "uncertainty" sentence
# followed by "percentage point(s)".
_GENERIC_UNCERTAINTY_BEFORE_RE = re.compile(
    r"(?:plus\s+or\s+minus|±|margin\s+of\s+error(?:\s+of)?)\s*$", re.I)
_GENERIC_UNCERTAINTY_SENT_RE = re.compile(r"\buncertainty\b", re.I)


def _generic_rank(sentence: str, num_start: int) -> Optional[int]:
    """A stated rank for the number, from a rank cue just before it
    in the same sentence ("debuts #2 globally with a score of 1336",
    "second at 70.87%", "moved Neon High to third overall at
    1,333"). The nearest cue wins; None when the sentence states no
    rank for this figure. Only the cue, never a derivation — a rank
    the sentence does not state stays unstated."""
    window = sentence[max(0, num_start - 45):num_start]
    best: Tuple[int, int] = (-1, 0)
    for m in re.finditer(r"#(\d+)\b", window):
        if m.start() > best[0]:
            best = (m.start(), int(m.group(1)))
    for m in re.finditer(
            r"\brank(?:ed|s|ing)?\s+#?(\d+)\b", window, re.I):
        if m.start() > best[0]:
            best = (m.start(), int(m.group(1)))
    for m in re.finditer(
            r"\brank(?:ed|s)?\s+(first|second|third|fourth|fifth)\b",
            window, re.I):
        if m.start() > best[0]:
            best = (m.start(), _GENERIC_RANK_WORDS[m.group(1).lower()])
    for m in re.finditer(
            r"\b(first|second|third|fourth|fifth)\b", window, re.I):
        if m.start() > best[0]:
            best = (m.start(), _GENERIC_RANK_WORDS[m.group(1).lower()])
    return best[1] if best[0] >= 0 else None


_GENERIC_RANK_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}


def _generic_is_results_continuation(sentence: str) -> bool:
    """True when the sentence reads as a continuation of a results
    listing: a scoring verb ("scored", "ranked", "placed", "topped",
    "led", "put") with a model token in the sentence. The benchmark
    carryover only fires for such sentences (or for uncertainty
    claims) — a sentence that merely sits after a benchmark section
    ("Their subtask-weighted rewards were 39.0%...") is about its
    own measure, not the previous benchmark's, and must not inherit
    it."""
    if not _MODEL_TOKEN_RE.search(sentence):
        return False
    return bool(re.search(
        r"\b(scored|achieved|reached|ranked|placed|topped|led|put|puts)\b",
        sentence, re.I))


def _generic_prior_benchmark(sentences: List[str], sent_idx: int,
                             window: int = 5) -> str:
    """The benchmark named in the sentences just before this one, or
    "" when none is named. A results continuation ("Fable 5.2 scored
    71.31%, Sonnet 5.5 scored 70.85%") inherits the benchmark of the
    sentence that introduced the results ("... 70.87% on Vals Index
    v2.2") — the scores are one ranking, split across sentences. The
    nearest benchmark-naming sentence decides: scan backwards and
    stop at the first sentence that names any benchmark — exactly
    one names it, two or more is a genuine ambiguity and nothing is
    inherited. The window is five sentences because the sentence
    splitter fragments abbreviations ("U.S. GDP." becomes two
    fragments), so the stated uncertainty two real sentences on can
    sit four fragments back. Only the curated phrase list counts (a
    CamelCase token is not enough here), and only when the current
    sentence names no benchmark of its own — a doc that moves on to
    another benchmark names it, and the scan stops there instead of
    reaching past it."""
    for j in range(sent_idx - 1, max(-1, sent_idx - 1 - window), -1):
        named = set()
        for p in _GENERIC_BENCHMARK_PHRASES:
            if re.search(r"\b" + re.escape(p) + r"\b", sentences[j], re.I):
                named.add(p)
        if named:
            return next(iter(named)) if len(named) == 1 else ""
    return ""


_GENERIC_EFFORT_RE = re.compile(r"^\s*(extra high|high|medium|low)\b", re.I)


def _generic_effort(sentence: str) -> str:
    """Thinking-level tier for a duration claim in a model table row
    ("Gemini 4 Neon Extra High: 61, $6.44 per task, 21.5 minutes" —
    the tier sits right after the model token). Returns the tier slug
    ("extra-high", "high", "medium", "low") or "" when no tier word
    follows a model token in the sentence."""
    for m in _MODEL_TOKEN_RE.finditer(sentence):
        after = sentence[m.end():m.end() + 20]
        em = _GENERIC_EFFORT_RE.match(after)
        if em:
            return em.group(1).lower().replace(" ", "-")
    return ""


# v1.8.9 (run-20 gap 11): a multiplier / speed-ratio claim — "three
# times as quickly as Carbon", "3x faster than Carbon", "twice as
# fast". _generic_numbers_in deliberately drops multipliers ("five
# times" is context, not a claim), so this pass scans sentences
# directly and mints its own claim kind instead of going through
# the number loop. A multiplier is a headline exaggeration metric
# by construction: it carries info_weight "low" and signal_role
# "bias" and never enters factual alignment — it only enters the
# cross-unit speed-ratio check, where measured durations either
# confirm it or catch it.
_GENERIC_MULTIPLIER_WORDS = {
    "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
    "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "twice": 2.0,
}
_GENERIC_MULTIPLIER_RE = re.compile(
    r"\b(?:(about|approximately|roughly|nearly|around)\s+)?"
    r"(one|two|three|four|five|six|seven|eight|nine|ten|twice|\d+(?:\.\d+)?)"
    r"\s+times\s+(?:as\s+)?(fast|faster|quickly|quick|slow|slower)\b",
    re.I)
_GENERIC_MULTIPLIER_X_RE = re.compile(
    r"\b(?:(about|approximately|roughly|nearly|around)\s+)?"
    r"(\d+(?:\.\d+)?)\s*x\s+(fast|faster|quickly|quick|slow|slower)\b",
    re.I)
# Gaps build 2026-12-10 (run-41 gap 2): multipliers are not only
# speed — "4x more accurate", "5x more usage", "2.8x launch token
# volume" are headline figures too, and the multiplier pass was the
# only reader that saw "x" at all. The "more" pattern's quality word
# is a closed set, so a stray "4x more" never mints a junk family.
# The bare "Nx <noun>" pattern takes the LAST noun as the kind
# ("launch token volume" is a volume, not a token count — the filler
# is greedy, so it takes "launch token" and leaves "volume") and
# never matches "more" (the more-pattern owns those).
_GENERIC_MULTIPLIER_MORE_KINDS = {
    "accurate": "accuracy", "accuracy": "accuracy",
    "usage": "usage", "efficient": "efficiency", "efficiency": "efficiency",
    "effective": "effectiveness", "powerful": "power", "capable": "capability",
    "reliable": "reliability",
}
_GENERIC_MULTIPLIER_MORE_RE = re.compile(
    r"\b(?:(about|approximately|roughly|nearly|around)\s+)?"
    r"(two|three|four|five|six|seven|eight|nine|ten|\d+(?:\.\d+)?)"
    r"\s*x\s+more\s+(accurate|accuracy|usage|efficient|efficiency|effective|powerful|capable|reliable)\b",
    re.I)
_GENERIC_MULTIPLIER_X_NOUN_RE = re.compile(
    r"\b(?:(about|approximately|roughly|nearly|around)\s+)?"
    r"(\d+(?:\.\d+)?)\s*x\s+(?!more\s)"
    r"(?:[a-z]+\s+){0,2}(volume|usage|accuracy|accurate|tokens?|requests?|models?|seats?)\b",
    re.I)


def _generic_multiplier_claims(sentences: List[str]) -> List[Dict]:
    """Multiplier claims in the sentences: value, direction, measured
    subject (nearest model token before the phrase, else the
    sentence's exactly-one model), and comparator baseline (the model
    after "than"/"as" following the speed word). A multiplier with no
    stated baseline still mints — the speed-ratio check then reports
    it as uncheckable rather than silently dropping a headline
    exaggeration.

    Gaps build 2026-12-10 (run-41 gap 2): multipliers are not only
    speed. "Nx more <quality>" ("4x more accurate", "5x more
    usage") and bare "Nx <noun>" ("2.8x launch token volume") mint
    too, with the kind as the family (accuracy / usage / volume /
    ...) instead of "speed", and direction "more". For those, the
    subject comes from "for <model>" after the phrase first — the
    footnote's nearest-before model is the BASELINE ("compared to
    Gemini 3 Pro ... 2.8x launch token volume ... for Gemini 4
    Neon"), not the subject — and the baseline falls back to
    "compared to"/"versus"/"against <model>" anywhere in the
    sentence. Non-speed multipliers are reported uncheckable with
    the right note in _speed_ratio_checks: no measured durations
    apply to them."""
    claims: List[Dict] = []
    seen = set()
    for si, sentence in enumerate(sentences):
        for rx, _rx_kind in ((_GENERIC_MULTIPLIER_RE, "speed"),
                             (_GENERIC_MULTIPLIER_X_RE, "speed"),
                             (_GENERIC_MULTIPLIER_MORE_RE, "more"),
                             (_GENERIC_MULTIPLIER_X_NOUN_RE, "noun")):
            for m in rx.finditer(sentence):
                qualifier = (m.group(1) or "").lower()
                word = m.group(2).lower()
                third = m.group(3).lower()
                if word in _GENERIC_MULTIPLIER_WORDS:
                    value = _GENERIC_MULTIPLIER_WORDS[word]
                else:
                    try:
                        value = float(word)
                    except ValueError:
                        continue
                if _rx_kind == "speed":
                    direction = ("faster" if third in ("fast", "faster", "quickly", "quick")
                                 else "slower")
                    kind = "speed"
                elif _rx_kind == "more":
                    direction = "more"
                    kind = _GENERIC_MULTIPLIER_MORE_KINDS.get(third, third)
                else:
                    direction = "more"
                    kind = _GENERIC_MULTIPLIER_MORE_KINDS.get(third, third)
                    if kind in ("token", "tokens"):
                        kind = "tokens"
                    elif kind in ("request", "requests"):
                        kind = "requests"
                    elif kind in ("model", "models"):
                        kind = "models"
                    elif kind in ("seat", "seats"):
                        kind = "seats"
                before = sentence[:m.start()]
                model_before = list(_MODEL_TOKEN_RE.finditer(before))
                subject_slug = ""
                subject_display = ""
                if _rx_kind != "speed":
                    # "for <model>" after the phrase is the subject —
                    # the nearest model BEFORE the phrase is often the
                    # baseline ("compared to Gemini 3 Pro ... 2.8x
                    # launch token volume ... for Gemini 4 Neon").
                    _for_m = re.search(
                        r"\bfor\s+(" + _MODEL_TOKEN_RE.pattern + r")",
                        sentence[m.end():m.end() + 80])
                    if _for_m:
                        subject_display = _for_m.group(1)
                        subject_slug = _model_slug(subject_display)
                if not subject_slug and model_before:
                    subject_display = model_before[-1].group(1)
                    subject_slug = _model_slug(subject_display)
                if not subject_slug:
                    sent_models = {_model_slug(mm.group(1)): mm.group(1)
                                   for mm in _MODEL_TOKEN_RE.finditer(sentence)}
                    if len(sent_models) == 1:
                        subject_slug = next(iter(sent_models))
                        subject_display = sent_models[subject_slug]
                after = sentence[m.end():m.end() + 40]
                baseline_slug = ""
                baseline_display = ""
                bm = re.search(
                    r"^\s*(?:than|as)\s+(" + _MODEL_TOKEN_RE.pattern + r")",
                    after)
                if bm:
                    baseline_display = bm.group(1)
                    baseline_slug = _model_slug(baseline_display)
                if not baseline_slug and _rx_kind != "speed":
                    # The baseline may sit before the phrase
                    # ("compared to Gemini 3 Pro over the same
                    # four-day launch timeframe: 2.8x launch token
                    # volume ...").
                    _cmp_m = re.search(
                        r"\b(?:compared to|versus|against)\s+("
                        + _MODEL_TOKEN_RE.pattern + r")", sentence)
                    if _cmp_m:
                        baseline_display = _cmp_m.group(1)
                        baseline_slug = _model_slug(baseline_display)
                clause = re.split(r"[;,]|\bbut\b", before, flags=re.I)[-1]
                if sentence.rstrip().endswith("?"):
                    stance = "question"
                elif re.search(r"\b(?:not|never|isn['’]t|wasn['’]t|cannot|can['’]t)\b", clause, re.I):
                    stance = "negated_or_qualified"
                elif re.search(r"\b(?:if|could|might|would|whether|hypothetically)\b", clause, re.I):
                    stance = "conditional"
                else:
                    stance = "asserted"
                dedup = (si, m.start(), value, subject_slug, baseline_slug, direction, stance, kind)
                if dedup in seen:
                    continue
                seen.add(dedup)
                raw = m.group(0).strip()
                label = (f"{value:g}x {direction} than "
                         f"{baseline_display or 'unstated baseline'}")
                if subject_display:
                    label = f"{label} — {subject_display}"
                claims.append({
                    "entity_key": f"generic|multiplier|{kind}|||{subject_slug or 'unstated'}",
                    "entity_label": label,
                    "numeric_value": float(value),
                    "unit": "x",
                    "raw_value": raw,
                    "version": "",
                    "shot_count": None,
                    "variant": "",
                    "claim_kind": "generic_quantitative",
                    "subject": subject_slug,
                    "subject_display": subject_display,
                    "metric": kind,
                    "benchmark": "",
                    "context": "",
                    "context_numbers": "",
                    "denominator": "",
                    "rel_direction": "",
                    "qualifier": qualifier,
                    "time": "",
                    "attribution": "",
                    "span": sentence.strip()[:200],
                    "mention_span": sentence,
                    "multiplier": float(value),
                    "assertion_status": stance,
                    "sentence_index": si,
                    "expression_offset_in_sentence": m.start(),
                    "multiplier_direction": direction,
                    "multiplier_baseline": baseline_slug,
                    "multiplier_baseline_display": baseline_display,
                    "info_weight": "low",
                    "signal_role": "bias",
                })
    return claims


# ── Headline position (v1.8.9, run-20 follow-on 1) ─────────────────────
# Taylor's ruling: headlines are weighted LOW for information quality
# — most news runs on exaggeration metrics through headlines — and are
# better read as bias detection + target-audience signal. A headline
# figure is therefore a claim with info_weight "low", signal_role
# "bias", and a from_headline marker, routed out of factual alignment
# into headline_weighting (compare), never counted as agreement,
# conflict, or a unique.
#
# The gap-8 conflict, resolved: the v1.8.8 r2 gap-8 rule ("Source
# lines are labels, never claims") stays INTACT — the Source line is
# still dropped as a sentence source, so its own words (publisher
# names, dates, "Published"/"Fetched" metadata) never mint claims.
# What is "un-dropped" is only the quoted TITLE span inside the Source
# line (or the title half of a "<Publisher> — <Title>" source_name),
# and only as position metadata: figures are minted from the title
# text alone, by two targeted passes (multiplier phrases; numbers with
# a benchmark cue nearby). A headline figure can never be a factual
# claim — it is marked from_headline and routed to bias — so gap-8's
# intent (a Source line is not a factual claim) holds by
# construction. What the conflict costs: headline figures OUTSIDE the
# two patterns (e.g. a headlined price) are not captured; catching
# them would mean running the generic extractor over title text,
# which re-opens gap-8's exact failure mode (header numbers minting
# as claims) and needs an Arch decision.
_HEADLINE_BENCH_CUE_RE = re.compile(
    r"\b(?:Intelligence\s+(?:Index|Score)|Index|Score|Benchmark|Exam)\b",
    re.I)


def _headline_title(text: str, source_name: str = "") -> str:
    """The doc's headline (article title), or "" when the doc carries
    none. First the quoted title in the first-line Source line
    ('Source: SiliconANGLE — "Google's latest ..." by ...'), else the
    title half of a "<Publisher> — <Title>" source_name. A bare
    publisher name (or "doc_N") yields no title — never guessed."""
    first_line = (text or "").split("\n", 1)[0]
    if first_line.strip().lower().startswith("source:"):
        m = re.search(r'"([^"]{4,200})"', first_line)
        if m:
            return m.group(1).strip()
    if source_name:
        # Separator must carry whitespace on both sides (" — ", " - "),
        # so a hyphenated publisher name ("AI-News") never splits.
        parts = re.split(r"\s+[—–]\s+|\s+-\s+", source_name, maxsplit=1)
        if len(parts) == 2 and len(parts[1].strip()) >= 4:
            return parts[1].strip()
    return ""


def _without_metadata(text: str) -> str:
    return "\n".join("" if _GENERIC_FEED_HEADER_LINE_RE.match(line.strip()) else line
                     for line in text.splitlines())


def headline_diagnostic(text: str, source_name: str) -> List[Dict]:
    title = _headline_title(text, source_name)
    entries = [{"doc_idx": 0, "claim": c} for c in _headline_figures(title)] if title else []
    return _headline_weighting(entries, lambda _: source_name)


def _era_suggestions(text: str, source: str, doc_idx: int) -> List[Dict]:
    """Accept only a complete price sentence and an adjacent explicit same-model rate reference."""
    money = r"\$\d+(?:\.\d+)?"
    month = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    date = month + r" (?:[12]\d|3[01]|[1-9])(?:, \d{4})?"
    price = re.compile(r"(?P<model>" + _MODEL_TOKEN_RE.pattern + r") (?:costs|is priced at) "
                       + money + r" per (?:task|million (?:input|output) tokens)\.", re.I)
    candidates = []
    for paragraph in re.split(r"\n\s*\n", text):
        sentences = _generic_split_sentences(paragraph)
        for statement, context in zip(sentences, sentences[1:]):
            match = price.fullmatch(statement)
            if not match:
                continue
            name = match.group("model")
            linked = re.fullmatch(r"That " + re.escape(name) + r" rate (?:will take|takes) effect on ("
                                  + date + r")\.", context, re.I)
            if linked:
                candidates.append(dict(document_index=doc_idx, source=source, subject=name,
                                       era="unknown", suggested_era="future", effective_date=linked[1],
                                       price_span=statement, context_span=context, review_required=True,
                                       basis="One price and one explicit same-model rate reference"))
    return candidates


def _span_gap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Character gap between two spans (0 when adjacent/overlapping)."""
    if b_end <= a_start:
        return a_start - b_end
    if a_end <= b_start:
        return b_start - a_end
    return 0


def _headline_score_claims(title: str) -> List[Dict]:
    """Benchmark-score figures in the headline: a number with a
    benchmark cue nearby ("61 Intelligence Score", "62 on Artificial
    Analysis"). The cue is a listed benchmark phrase or a bare
    Intelligence Index/Score/Index/Benchmark/Exam word; the NEAREST
    cue to the number wins, so "SWE-bench 76.2, Terminal-Bench 59.3"
    keys each score to its own benchmark. Skipped: 4-digit years,
    version tokens ("Gemini 4"), numbers glued to a preceding letter
    ("Work360"), and magnitudes other than "%" ("$3", "2 million" are
    not benchmark scores)."""
    claims: List[Dict] = []
    seen = set()
    for m in _GENERIC_DIGIT_RE.finditer(title):
        digits = m.group(2)
        if re.fullmatch(r"\d{4}", digits) and 1900 <= int(digits) <= 2099:
            continue
        if _generic_is_version(title, m.start(), m.end()):
            continue
        if m.start() > 0 and title[m.start() - 1].isalpha():
            continue
        magnitude = (m.group(3) or "").strip()
        # Gaps build 2026-12-06 (G10): the word form "percent" /
        # "per cent" is a percent magnitude, same as "%" — a title
        # score written "61.8 percent" is still a score.
        if magnitude and magnitude.lower() not in ("%", "percent", "per cent"):
            continue
        try:
            value = float(digits.replace(",", ""))
        except ValueError:
            continue
        start, end = m.start(), m.end()
        win_start = max(0, start - 40)
        window = title[win_start:end + 40]
        best = None  # (distance, cue_text, canonical_phrase_or_"")
        for p in _GENERIC_BENCHMARK_PHRASES:
            for pm in re.finditer(r"\b" + re.escape(p) + r"\b", window, re.I):
                dist = _span_gap(start, end,
                                 win_start + pm.start(), win_start + pm.end())
                if best is None or dist < best[0]:
                    best = (dist, pm.group(0), p)
        for cm in _HEADLINE_BENCH_CUE_RE.finditer(window):
            dist = _span_gap(start, end,
                             win_start + cm.start(), win_start + cm.end())
            if best is None or dist < best[0]:
                best = (dist, cm.group(0), "")
        if best is None:
            continue
        bench_display = best[2] or best[1]
        bench_slug = re.sub(r"[^a-z0-9]+", "-", bench_display.lower()).strip("-")
        before = title[:start]
        model_before = list(_MODEL_TOKEN_RE.finditer(before))
        subject_slug = ""
        subject_display = ""
        if model_before:
            subject_display = model_before[-1].group(1)
            subject_slug = _model_slug(subject_display)
        if not subject_slug:
            sent_models = {_model_slug(mm.group(1)): mm.group(1)
                           for mm in _MODEL_TOKEN_RE.finditer(title)}
            if len(sent_models) == 1:
                subject_slug = next(iter(sent_models))
                subject_display = sent_models[subject_slug]
        dedup = (value, bench_slug, subject_slug)
        if dedup in seen:
            continue
        seen.add(dedup)
        label = bench_display
        if not re.search(r"\b(score|index|benchmark|exam)$", bench_display, re.I):
            label = f"{bench_display} score"
        if subject_display:
            label = f"{label} — {subject_display}"
        claims.append({
            "entity_key": f"generic|headline|score|bench={bench_slug}||{subject_slug or 'unstated'}",
            "entity_label": label,
            "numeric_value": float(value),
            "unit": "percent" if magnitude == "%" else "",
            "raw_value": m.group(0).strip(),
            "version": "",
            "shot_count": None,
            "variant": "",
            "claim_kind": "generic_quantitative",
            "subject": subject_slug,
            "subject_display": subject_display,
            "metric": "score",
            "benchmark": bench_slug,
            "context": bench_display,
            "context_numbers": f"bench={bench_slug}",
            "denominator": "",
            "rel_direction": "",
            "qualifier": "",
            "time": "",
            "attribution": "",
            "span": title.strip()[:200],
            "headline": title,
            "from_headline": True,
            "info_weight": "low",
            "signal_role": "bias",
        })
    return claims


def _headline_figures(title: str) -> List[Dict]:
    """Figures stated in the headline itself: multiplier phrases
    (reusing _generic_multiplier_claims on the title alone) and
    benchmark scores (_headline_score_claims). Every figure carries
    from_headline + info_weight low + signal_role bias. The generic
    number loop never sees the title (gap-8: the Source line is
    dropped as a sentence source), so these two targeted passes are
    the only way headline figures surface — and they surface as bias
    signal, never as facts."""
    figures: List[Dict] = []
    if not title or not title.strip():
        return figures
    for c in _generic_multiplier_claims([title]):
        figures.append({**c, "from_headline": True, "headline": title})
    figures.extend(_headline_score_claims(title))
    return figures


def _generic_first_cue_family(sentence: str) -> str:
    """The family of the earliest metric cue in the sentence, or ""
    when the sentence names no metric. Used by the list rule: a
    number preceded by a model token in a sentence that names a
    metric is that metric's figure.

    Gaps build 2026-12-10 (run-41 gap 3): a count noun is not a
    metric — "Telling models to ..." names models as the sentence's
    subject, not as the number's metric, so the first cue must skip
    the count-noun families (agents / models / seats / connectors /
    users). Without this the 0.150 memory-gain cut in the Nov 9
    packet reads as a "models" claim instead of a memory claim.
    The pre-existing count families (tokens, parameters, ...) keep
    their own history and are untouched here."""
    best = None
    for rx, family in _GENERIC_METRIC_CUES:
        if family in ("agents", "models", "seats", "connectors", "users"):
            continue
        m = rx.search(sentence)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), family)
    return best[1] if best else ""


_BOTH_MODELS_RE = re.compile(
    r"\b[Bb]oth models (?:scored|posted|achieved|earned|got|reached|managed)\b", re.I)


def _split_both_models_claims(claims: List[Dict], text: str) -> List[Dict]:
    """Anaphora split (RC11 contract fix, R29-01 / Arch Decision 2B):
    one numeric occurrence can support multiple claims. A
    subject-'' claim whose span reads "Both models scored X"
    splits into two claims — one per model named before the
    sentence in the same paragraph — when exactly two distinct
    model slugs precede it. Any other shape (no antecedents, one,
    three or more) leaves the claim untouched: the split never
    guesses."""
    out: List[Dict] = []
    for c in claims:
        span = c.get("span", "") or ""
        if c.get("subject", "") or not _BOTH_MODELS_RE.search(span):
            out.append(c)
            continue
        idx = text.find(span[:60]) if span else -1
        if idx < 0:
            out.append(c)
            continue
        before = text[:idx]
        para = before.rsplit("\n\n", 1)[-1][-2000:]
        slugs: Dict[str, str] = {}
        for m in _MODEL_TOKEN_RE.finditer(para):
            slugs.setdefault(_model_slug(m.group(0)), m.group(0))
        if len(slugs) != 2:
            out.append(c)
            continue
        for slug, disp in slugs.items():
            dup = dict(c)
            dup["subject"] = slug
            dup["subject_display"] = disp
            # Subject-attribution build 2026-12-08: the split binds
            # the owner too — the duplicated claim is that model's
            # figure, not an unclear one.
            dup["owner"] = slug
            dup["owner_evidence"] = span[:200]
            dup["owner_clear"] = True
            dup["entity_key"] = dup["entity_key"].replace("||unstated", f"||{slug}")
            out.append(dup)
    return out


def extract_generic_quantitative_claims(
    text: str,
    source_name: str = "",
    existing_claims: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Bounded generic quantitative-claim fallback (v1.8.6, P2; v1.8.7
    roles).

    Extracts numbers that carry a metric cue from ordinary sentences
    and returns them in the same shape as extract_numeric_claims, plus
    claim_kind "generic_quantitative" and the Arch fields: source span,
    entity, metric, value, unit, context/denominator, qualifier,
    variant, time, attribution. Dedupes against *existing_claims*
    (mapped extraction) by (sentence, value), so a mapped benchmark
    score is never double-counted. Returns [] for empty text.

    v1.8.7: the entity key carries the number's ROLE —
    generic|{role}|{family}|{ctx}|{denom}|{subject} — so a percentage,
    a cost, a size, a duration, a measurement and a task count are
    different identities even when they share a metric family.
    """
    if not text or not text.strip():
        return []
    header_org = _generic_header_org(text)
    # v1.8.7: skip the first line when it is a feed header ("COVERAGE
    # — TechTimes", "PRIMARY SOURCE — Anthropic") — the header's own
    # words ("coverage") must never become a claim subject, and the
    # header line is a label, not a sentence.
    body = text
    first_line = text.split("\n", 1)[0]
    if _GENERIC_HEADER_ORG_RE.match(first_line):
        body = text.split("\n", 1)[1] if "\n" in text else ""
    sentences = _generic_split_sentences(_without_metadata(body))
    # v1.8.8 r2: drop feed-header label lines (gap 8) before the
    # sentence loop — a "Source: ..." line is a label, never a claim.
    sentences = [s for s in sentences
                 if not _GENERIC_FEED_HEADER_LINE_RE.match(s.strip())]
    first_person_hits = len(_GENERIC_FIRST_PERSON_RE.findall(text))
    # Doc-level attribution only for docs that speak in the first
    # person at least twice ("We're introducing", "Our researchers") —
    # a coverage doc's stray "we asked" must not re-attribute the
    # vendor's figures to the coverage publisher.
    doc_attribution = header_org if (header_org and first_person_hits >= 2) else ""
    existing_pairs = set()
    if existing_claims:
        for c in existing_claims:
            raw = str(c.get("raw_value", "")).strip().lstrip("$").rstrip("%")
            val = c.get("numeric_value")
            if val is None or not raw:
                continue
            for si, s in enumerate(sentences):
                if raw in s:
                    existing_pairs.add((si, float(val)))
    # v1.8.8: the table rows, parsed once and reused by the table-row
    # pass below, plus the line label each sentence sits on — a bare
    # "Model N%" fragment ("Fable 5.1 31.4% matches") on a benchmark
    # row line is that row's score (item 3 — the run-11 medium
    # coverage gap: the row parser only reads a row's first clause,
    # so later-clause fragments never mint).
    table_rows = _parse_table_rows(text)
    sent_line_bench: List[str] = []
    for s in sentences:
        s_clean = s.strip().lstrip("-•* ")
        bench = ""
        for row in table_rows:
            if s_clean and (s_clean in row["line"] or row["line"].startswith(s_clean[:120])):
                bench = row["benchmark_name"]
                break
        sent_line_bench.append(bench)
    claims: List[Dict] = []
    _sent_pair_tiers: Dict[int, Dict[int, str]] = {}  # per-sentence pricing-pair tiers (v1.8.9 gap 2c)
    for si, sentence in enumerate(sentences):
        numbers = _generic_numbers_in(sentence, sentences[si - 1] if si > 0 else "")
        # Subject-attribution build 2026-12-08 (Arch's brief): the
        # sentence's owner bindings, computed once — the respectively
        # pair binds its two numbers directly, and the clause owners
        # (sentence lead, "On <Bench>," lead, line label, reporting
        # verb, second clause) bind the numbers that follow them.
        _resp_overrides = _respectively_owners(sentence, numbers)
        _sent_owners = _sentence_owners(sentence)
        prev_subject: Tuple[str, str] = ("", "")
        prev_num: Optional[Dict] = None
        for num in numbers:
            if (si, num["value"]) in existing_pairs:
                continue
            if num["start"] > 0 and sentence[num["start"] - 1] == "#":
                # v1.8.9 (run-20 gap 12): "#2" is a rank, not a
                # count — "debuts #2 globally" and "ranks #2 on
                # steerability" minted as task counts and pooled
                # with real scores. A hash immediately before the
                # digits marks a ranking, never a measurement.
                continue
            if num.get("currency"):
                clause = _generic_clause(sentence, num["start"], num["end"])
                family = "grants" if re.search(r"\bgrants?\b", clause, re.I) else "cost"
            elif num.get("size"):
                # A size ("283 KB", "25 KB") bypasses metric cues —
                # it is a size, whatever the sentence's nouns say.
                family = "size"
            elif num.get("duration"):
                # A duration under a completion verb ("took 30 hours").
                family = "duration"
            else:
                # RC11 (run-30 gap A1): when the magnitude-letter rule
                # named the count ("572B, which counts ... parameters"),
                # that noun IS the family — the cue scan would re-key
                # it by a nearer word ("multi-token" -> tokens) and
                # the figure would never meet the 560B parameters
                # claims.
                family = num.get("magnitude_noun") or _generic_metric(sentences, si, num, numbers)
            line_bench = ""
            if not family:
                # v1.8.7 list rule: a number preceded by a model token
                # within 20 chars, in a sentence that names a metric,
                # is that metric's figure ("Fable 5.2 49.1%" in prose
                # is a score; "Opus 5.5 0.838" is a score). The
                # sentence's first cue names the metric.
                before20 = sentence[max(0, num["start"] - 20):num["start"]]
                if _MODEL_TOKEN_RE.search(before20):
                    family = _generic_first_cue_family(sentence)
                if not family:
                    # v1.8.8 line-label fallback: a bare "Model N%"
                    # fragment on a table-row line is that row's
                    # benchmark score ("Fable 5.1 31.4% matches" on
                    # the AutomationBench line). Only when the
                    # sentence names no benchmark of its own — the
                    # AA-Briefcase guard: a summary line's own
                    # benchmark ("RoboDojo Sim: Astra 29.8%") wins
                    # over the row label, and Region 0.5 already
                    # reads that one as a score.
                    if (sent_line_bench[si] and num.get("unit") == "percent"
                            and _MODEL_TOKEN_RE.search(before20)
                            and not _generic_benchmark_phrase(sentence)
                            and not _generic_benchmark(sentence, num["start"])):
                        family = "score"
                        line_bench = sent_line_bench[si]
                if not family:
                    continue
            subject_slug, subject_display = _generic_subject(sentence, num, numbers)
            if not subject_slug:
                # v1.8.10b (RC10b, run-26 gap 3 follow-on): a number
                # that is itself a comparison baseline never takes
                # the exactly-one subject. "59.7 against 50.0" — the
                # 50.0 is the thing measured AGAINST, not the
                # sentence's subject's figure (59.7 is Kimi's, 50.0
                # is SWE-2.1's). Without this, adding Kimi to the
                # model registry made the CellCog prose 50.0 a
                # kimi-k3-1 claim, which poisoned the merge for the
                # whole 50.0 figure (two stated groups matching, so
                # the unstated prose 50.0 could attach to neither
                # and the 50.0 alignment vanished). A baseline number
                # stays unstated and the merge attaches it by value.
                _num_before = sentence[max(0, num["start"] - 30):num["start"]]
                _is_baseline_num = bool(re.search(
                    r"\b(?:against|than|vs\.?|versus|compared\s+(?:with|to))\s*$",
                    _num_before, re.I))
                # v1.8.9 (run-20 gap 2a follow-on): a sentence naming
                # exactly one model states that model's figures —
                # "Gemini 4 Carbon, introductory: $2.00 in, $10.00
                # out, best index score 60." is Carbon's 60, but the
                # clause-scoped subject check never sees the model
                # (it sits before an earlier number in the sentence),
                # so the 60 pooled bench-less with Neon's 55. Two
                # named models stay ambiguous, as before.
                _sent_models: Dict[str, str] = {}
                # v1.8.10b (RC10b, run-26 gap 3): scope the
                # exactly-one set to the number's own semicolon
                # segment. A sentence can carry two independent
                # clauses separated by ";" — "SWE-2.1 captures 27.3%
                # of flags ...; Claude Opus 5.5 (34.5)" — and the
                # whole-sentence set made the lone model token in the
                # OTHER clause the subject of every number in the
                # sentence. A model token outside the number's
                # segment never counts; a number whose own segment
                # names no model stays unstated instead of being
                # misattributed.
                _seg_start = sentence.rfind(";", 0, num["start"]) + 1
                _seg_end = sentence.find(";", num["end"])
                if _seg_end == -1:
                    _seg_end = len(sentence)
                # Worker B (v1.8.9 correction): a model token after
                # the next number is skipped only when it is that
                # later number's "for <Model>" owner ("refrained ...
                # in 99.93% of cases, compared to 94.49% for GPT-5.6
                # Cyber" — GPT-5.6 Cyber is the 94.49%'s model, and
                # giving it to the 99.93% misattributes the figure;
                # "reached 40.3% recall versus 32.0% for GPT-6
                # Astra" — Astra is the 32.0%'s baseline, not the
                # 40.3%'s subject). A model named after a cost +
                # effort label ("45.5% at $1.26 per test for Neon
                # Low") labels the whole pair and still counts — the
                # blanket "after the next number" skip wrongly
                # unstated Neon Low's 45.5%. The comparator
                # exclusion below also covers the "compared to
                # <num>% for <Model>" shape; this check is the
                # belt-and-braces for it.
                _next = min(
                    [n for n in numbers if n["start"] > num["end"]],
                    key=lambda n: n["start"], default=None)
                for _mm in _MODEL_TOKEN_RE.finditer(sentence):
                    if _mm.start(1) < _seg_start or _mm.start(1) >= _seg_end:
                        continue
                    # Worker B (v1.8.9 correction, Nov 7 48.5 — ported
                    # from repo-work; the RC3 port dropped it): a model
                    # token after the next number is that later
                    # number's "for <Model>" owner ("the new model
                    # achieved 48.5%, up from 32.1% for GPT-5.6
                    # Cyber" — GPT-5.6 Cyber owns the 32.1%, not the
                    # 48.5%), so it never counts toward the
                    # exactly-one set for this number. The figure
                    # mints unstated and the compare merge attaches it
                    # to the one value-matching stated group — or
                    # leaves it unstated when no group matches, never
                    # guessed. Only the bare "% for " / "for " gap
                    # fires: a cost + effort label in between ("45.5%
                    # at $1.26 per test for Neon Low") still counts.
                    if _next is not None and _mm.start() >= _next["start"]:
                        between = sentence[_next["end"]:_mm.start()]
                        if re.fullmatch(r"\s*(?:%|percent)?\s*for\s+",
                                        between, re.I):
                            continue
                    # A model named only as a comparator ("32% lower
                    # cost per task than Carbon", "faster than Opus",
                    # "9.6 points above Argon") is the thing measured
                    # AGAINST, not the measured subject — it never
                    # counts toward the exactly-one set, or Neon's 32%
                    # would read as Carbon's. Likewise a model named
                    # only as a parenthetical price gloss ("(Argon:
                    # $9.95)") labels that price's owner, not the
                    # sentence's subject for other numbers — but a
                    # "Model: <figures>" header ("Gemini 4 Hydrogen:
                    # $1.50 in, $7.50 out, best index score 54.")
                    # DOES own the figures that follow it, so the
                    # colon exclusion only fires inside parentheses.
                    # Worker B: the comparator may sit a number and a
                    # "for" away ("compared to 94.49% for GPT-5.6
                    # Cyber") — that model is still the baseline.
                    _before = sentence[max(0, _mm.start() - 40):_mm.start()]
                    # v1.8.10b (RC10b, run-26 gap 3): "trails" /
                    # "lags (behind)" / "behind" are comparators too
                    # — "SWE-2.1 trails Claude Opus 5.5 (65.8)" names
                    # Opus as the baseline, not the subject, and the
                    # whole-sentence set made the 50.0 Opus's. The
                    # optional trailing capitalised word is the model
                    # family that sits between the comparator and the
                    # model token ("trails Claude Opus 5.5", "than
                    # Claude Opus 5.5").
                    if re.search(r"\b(?:than|vs\.?|against|versus|above|below|compared\s+(?:with|to)|trails?|lags?|behind)\b(?:\s+[A-Z][a-z]+)?\s*$",
                                 _before, re.I):
                        continue
                    if re.search(r"\b(?:than|vs\.?|against|versus|above|below|compared\s+(?:with|to))\b(?:[\d\s.,%]*\bfor\b)?\s*$",
                                 _before, re.I):
                        continue
                    # Subject-attribution build 2026-12-08 (guard G3):
                    # the "beats" family — beats, outperform, edges
                    # out, surpass — plus "than both A and B" and
                    # "<verb> ... including A and B" lists. A model
                    # named only as the thing beaten never counts
                    # toward the exactly-one set, or the winner's
                    # figure reads as the loser's (run 39: Nano's
                    # 5.22% and 450M, and ElevenLabs' 5.38%, all
                    # minted subject "mistral").
                    if _model_token_is_comparator(sentence, _mm.start(1), _mm.end(1),
                                                  num["start"]):
                        continue
                    if re.match(r"\s*:", sentence[_mm.end():_mm.end() + 4]) and \
                            sentence.rfind("(", 0, _mm.start()) > sentence.rfind(")", 0, _mm.start()):
                        continue
                    _sent_models[_model_slug(_mm.group(1))] = _mm.group(1)
                if len(_sent_models) == 1 and not _is_baseline_num:
                    subject_slug = next(iter(_sent_models))
                    subject_display = _sent_models[subject_slug]
            # v1.8.7 pair-subject inheritance: the second member of a
            # pair ("Opus 5.5 0.655 and 0.838", "Sonnet 4.6 0.330 and
            # 0.364") inherits the first member's subject — the model
            # token sits before the first number, not the second, and
            # without it the two models' scores collapse into one
            # unstated group and read as a conflict.
            if not subject_slug and prev_num is not None and prev_subject[0]:
                between = sentence[prev_num["end"]:num["start"]]
                if re.fullmatch(r"\s*(?:and|to|vs\.?|,)\s*", between):
                    subject_slug, subject_display = prev_subject
            # v1.8.10b-first-party-rc10c (item 5): a count of a table's
            # rows or columns belongs to the table, never to a model
            # named in the sentence — "It still trails Claude Opus
            # 5.5 on all five rows of Cognition's own table" used to
            # mint a 5.0-rows claim FOR Opus 5.5 (exactly-one rule),
            # and the wrong-entity claim shipped as a single-source
            # headline. The figure still mints (the table does have
            # five rows) but the subject abstains: unstated, not a
            # model. A model's figure is never expressed as a count
            # of rows, so clearing the subject here loses nothing.
            if family in ("rows", "columns"):
                subject_slug, subject_display = "", ""
            # Subject-attribution build 2026-12-08: owner binding.
            # Respectively-pair first, then the nearest preceding
            # clause owner, then the segment machinery above. The
            # evidence is the text that supports the binding; a number
            # no path binds stays owner-unclear (subject ""). A
            # rows/columns count belongs to the table, never to a
            # model, so the overrides never apply to it.
            _owner_evidence = ""
            _resp_bench = ""
            if family not in ("rows", "columns"):
                if num["start"] in _resp_overrides:
                    subject_slug, subject_display, _owner_evidence, _resp_bench = \
                        _resp_overrides[num["start"]]
                else:
                    _lead = [o for o in _sent_owners if o[0] <= num["start"]]
                    _for_owner = None
                    # A number whose own owner is named AFTER it
                    # ("... up from 32.1% for GPT-5.6 Cyber") is not
                    # the lead's figure: the "for/by <Model>" owner
                    # owns it. The machinery's seg-after path already
                    # finds registry models there; this catches
                    # non-registry owners ("for Nano") — a single
                    # all-caps token ("for OLC") is a test name,
                    # never an owner. "by" is narrower than "for":
                    # a "by <Name>" after a number is as often a
                    # passive agent ("classified by Mozilla", "deemed
                    # by the panel") as an owner, so "by" binds only
                    # a MODEL owner ("by GPT-5.6 Cyber"), never a
                    # bare org or topic word. When the for-owner is
                    # the lead's own owner it is the same binding, so
                    # it is discarded and the lead handles it.
                    _next_start = min(
                        [n["start"] for n in numbers if n["start"] > num["end"]],
                        default=len(sentence))
                    _after = sentence[num["end"]:_next_start]
                    _fm = re.search(
                        r"\b(for|by)\s+(" + _OWNER_PHRASE + r")\b", _after)
                    if _fm and _owner_phrase_valid(_fm.group(2)) and \
                            (len(_fm.group(2).split()) >= 2
                             or not _fm.group(2).isupper()) and \
                            (_fm.group(1) == "for"
                             or _owner_phrase_is_model(_fm.group(2))):
                        _for_slug = _owner_phrase_slug(_fm.group(2))
                        if not _lead or not _owner_slug_equivalent(_for_slug, _lead[-1][1]):
                            _for_owner = (_for_slug, _fm.group(2), _fm.group(0))
                    # A possessive immediately before the number
                    # ("Argon's 50") names the number's owner — the
                    # lead must not steal it. The machinery's
                    # baseline helper owns possessives (it maps
                    # "Argon" to its canonical "gemini-4-argon");
                    # when the machinery found nothing there, the
                    # possessive phrase itself is the owner. The
                    # possessive must be IMMEDIATE (only whitespace
                    # between "'s" and the number): "Cohere's
                    # Transcribe 2 scored 4.39%" is Cohere's model
                    # doing the scoring, not a competing owner.
                    _poss = None
                    _before = sentence[max(0, num["start"] - 40):num["start"]]
                    _pm = re.search(r"(" + _OWNER_PHRASE + r")'s\s*$", _before)
                    if _pm and _owner_phrase_valid(_pm.group(1)):
                        _poss = (_owner_phrase_slug(_pm.group(1)),
                                 _pm.group(1), _pm.group(0))
                    # The machinery's subject may already be the
                    # canonical alias of the lead/for-owner
                    # ("Argon" -> "gemini-4-argon"): keep the
                    # machinery's form when they are alias-equivalent
                    # — a trailing-suffix alias is the same system
                    # under its full name, not a competing owner.
                    _mach_equiv = lambda _s: bool(subject_display) and \
                        _owner_slug_equivalent(_s, subject_slug)
                    _window_ev = sentence[
                        max(0, num["start"] - 80):num["end"] + 40].strip()
                    if _for_owner:
                        if not _mach_equiv(_for_owner[0]):
                            subject_slug, subject_display, _owner_evidence = _for_owner
                        elif subject_display:
                            _owner_evidence = _window_ev
                    elif _poss:
                        if not _mach_equiv(_poss[0]):
                            subject_slug, subject_display, _owner_evidence = _poss
                        elif subject_display:
                            _owner_evidence = _window_ev
                    elif _lead:
                        if not _mach_equiv(_lead[-1][1]):
                            subject_slug = _lead[-1][1]
                            subject_display = _lead[-1][2]
                            _owner_evidence = _lead[-1][3]
                        elif subject_display:
                            _owner_evidence = _window_ev
                    elif subject_display:
                        _owner_evidence = _window_ev
            ctx_key, ctx_display = _generic_context_numbers(sentence, num)
            denominator = _generic_denominator(sentence, num["end"], numbers)
            if family == "cost" and not denominator and num.get("currency"):
                # v1.8.9 (run-20 gap 2c): a $ amount's pricing tier
                # is its denominator. "$2.00 in" is Carbon's intro
                # INPUT price and "$2.12" is an AutomationBench cost
                # per run; both minted as bare generic cost with
                # denom "", so they falsely aligned. The tier comes
                # from the positional pair rule on the sentence, then
                # the in/out abbreviation right after the amount
                # ("$2.00 in, $10.00 out" — the full-word pair rule
                # never sees "in"/"out"). The abbreviation must be
                # followed by a list separator, not prose ("$2.00 in
                # the first week" is not an input price).
                if si not in _sent_pair_tiers:
                    _sent_pair_tiers[si] = _pricing_pair_tiers(sentence)
                tier = _sent_pair_tiers[si].get(num["start"] + 1, "")
                if not tier:
                    after = sentence[num["end"]:num["end"] + 12]
                    ab = re.match(r"\s*(in|out|cached|cache|batch)\b\s*(?:[,/]|and\b|$)",
                                  after, re.I)
                    if ab:
                        tier = _DOT_LIST_TIER_WORDS[ab.group(1).lower()]
                if tier:
                    denominator = tier
            qualifier = _generic_qualifier(sentence, num["start"])
            benchmark = _generic_benchmark(sentence, num["start"])
            # Subject-attribution build 2026-12-08: a word error rate
            # is a score for the clause-benchmark refinement (it was
            # "score" before the family split) — only the key family
            # changed, not the benchmark handling.
            if family in _SCORE_FAMILIES:
                # v1.8.8: a score carries the benchmark its clause
                # names when the CamelCase detector misses it ("CVE
                # Rediscovery", "Terminal-Bench-Science"), so it keys
                # exactly onto the table-row group instead of
                # attaching through the merge — and the claim's
                # benchmark field says what it is a score on. A
                # phrase that EXTENDS the CamelCase token ("RoboDojo
                # Sim" over "RoboDojo") is the fuller name and wins.
                clause_a, clause_b = _generic_clause_span(sentence, num["start"], num["end"])
                clause_bench = _generic_benchmark_phrase(sentence[clause_a:clause_b])
                if clause_bench and (not benchmark or clause_bench.startswith(benchmark)) \
                        and not _generic_own_phrase_unknown_benchmark(sentence, num["start"]):
                    benchmark = clause_bench
                elif not clause_bench:
                    # v1.8.10b (RC10b, run-26 gap 3 follow-on): the
                    # clause's own CamelCase benchmark wins the same
                    # way the phrase-list one does. "SWE-2.1 achieves
                    # 80% on ExploitBench and 27.3% flags captured
                    # via intended exploits on ExploitGym." — the
                    # 27.3% is an ExploitGym figure, but the
                    # sentence-level resolver returned ExploitBench
                    # (the nearest benchmark BEFORE the number)
                    # because the "on ExploitGym" attachment sits
                    # past its 40-char window. The clause names
                    # exactly one CamelCase benchmark, ExploitGym,
                    # and ExploitBench is not in the clause — so the
                    # clause's name wins. A clause naming two
                    # benchmarks stays ambiguous and keeps the
                    # sentence-level assignment.
                    _clause_camel = [m.group(0) for m in _GENERIC_CAMEL_RE.finditer(
                        sentence[clause_a:clause_b])
                        if m.group(0).lower() not in _GENERIC_BENCH_ORG_STOPLIST]
                    if len(set(_clause_camel)) == 1 \
                            and _clause_camel[0] != benchmark \
                            and benchmark not in sentence[clause_a:clause_b]:
                        benchmark = _clause_camel[0]
                if not benchmark and not _generic_own_phrase_unknown_benchmark(sentence, num["start"]):
                    # The benchmark may sit in another clause of the
                    # same sentence ("... in its internal CVE
                    # Rediscovery evaluation, compared with 78.3% for
                    # Mythos 5.1" — the 78.3% is a figure in that
                    # evaluation). Use the sentence's benchmark only
                    # when it names exactly one — two named benchmarks
                    # is a genuine ambiguity, left bench-less for the
                    # merge. The merge's ambiguity guard refuses to
                    # guess when a near value sits on another
                    # benchmark (78.3 vs protein 79.1), so a score
                    # left bench-less here never aligns.
                    # v1.8.8 r2: only benchmarks named BEFORE the
                    # number count — a benchmark named in a LATER
                    # clause belongs to a later figure, and using it
                    # mislabels this one ("... scores 77.2 against
                    # 76.2; on Terminal-Bench 2.0, 59.3 ..." gave the
                    # SWE-bench 76.2 a Terminal-Bench key, a false
                    # conflict; "out of 100 ... OSWorld-Verified ..."
                    # gave a scale marker an OSWorld key).
                    before = sentence[:num["start"]]
                    named = set()
                    for m in _GENERIC_CAMEL_RE.finditer(before):
                        if m.group(0).lower() not in _GENERIC_BENCH_ORG_STOPLIST:
                            named.add(m.group(0))
                    for p in _GENERIC_BENCHMARK_PHRASES:
                        if re.search(r"\b" + re.escape(p) + r"\b", before, re.I):
                            named.add(p)
                    if len(named) == 1:
                        benchmark = next(iter(named))
            if line_bench:
                # v1.8.8 line-label fallback: the row's benchmark is
                # the claim's benchmark.
                benchmark = line_bench
            if not benchmark and family in ("score", "uncertainty", "word error rate"):
                # v1.8.9 (run-20 gap 14): the benchmark may sit in the
                # sentence that introduced the results, not this one —
                # "Fable 5.2 scored 71.31%, Sonnet 5.5 scored 70.85%"
                # is the continuation of the Vals ranking the previous
                # sentence opened ("... 70.87% on Vals Index v2.2"),
                # and the uncertainty sentence two lines on ("Its
                # published uncertainty for Neon is plus or minus
                # 0.94...") belongs to the same ranking. Two gates, so
                # a nearby benchmark never owns an unrelated figure:
                # the current sentence must name NO benchmark phrase
                # of its own (a sentence naming two — "Artificial
                # Analysis's separate Coding Agent Index" — is
                # ambiguous in itself, and reaching back past it to
                # an older benchmark is wrong), and it must be a
                # results continuation (scoring verb + model token)
                # or an uncertainty claim — a sentence that merely
                # sits after a benchmark section ("Their subtask-
                # weighted rewards were 39.0%...") is about its own
                # measure and inherits nothing.
                # v1.8.9: never carry a benchmark into a sentence that
                # names its own benchmark in words the phrase list does
                # not know ("this Gray Swan benchmark") — the carried
                # benchmark would be factually wrong AND it breaks the
                # subject-merge chain (the bench-less Gray Swan 0.0 is
                # the one value-match that routes the 0.09% safety
                # figure into the Terminal-Bench Science mismatch
                # group; benching it left the 0.09 stranded in the
                # bench-less pool, where the modal paired it with
                # Kingy's 10.1% as a false conflict).
                if not _generic_benchmark_phrase(sentence) and \
                        not re.search(r"\bbenchmark\b", sentence, re.I) and \
                        (family == "uncertainty"
                         or _generic_is_results_continuation(sentence)):
                    benchmark = _generic_prior_benchmark(sentences, si)
            attribution = _generic_attribution(sentence, doc_attribution)
            # v1.8.9 (run-20 gap 11): a duration claim in a model
            # table row carries its thinking-level tier (Neon Extra
            # High 21.5 min vs Neon High 14.8 min are different
            # durations, not one claim) — the tier rides in the ctx
            # slot as effort=, the same way bench= does.
            effort = _generic_effort(sentence) if family == "duration" else ""
            # v1.8.9 (run-20 gap 14): a stated rank rides on the
            # claim so the separability check can stack score +
            # uncertainty + rank + source direction instead of
            # collapsing to one verdict.
            rank = _generic_rank(sentence, num["start"]) if family in _SCORE_FAMILIES else None
            # v1.8.9 (run-20 gap 10 residual): a board score whose
            # sentence says the board MOVED ("Arena's November 18
            # board moved Neon High to third overall at 1,333") is a
            # revision of the earlier board value, not a second
            # measurement that agrees with it. The marker rides on
            # the claim; compare_documents surfaces the revision
            # instead of aligning it.
            revision = False
            revision_cue = ""
            revision_date = ""
            if family in _SCORE_FAMILIES and re.search(
                    r"\b(?:arena|board|leaderboard)\b", sentence, re.I):
                _rev_m = re.search(
                    r"\b(board\s+moved|updated|revised|revisions?|now\s+at|"
                    r"dropped\s+to|fell\s+to|rose\s+to|climbed\s+to|"
                    r"slipped\s+to|moved\s+(?:\w+\s+)?to)\b",
                    sentence, re.I)
                if _rev_m:
                    revision = True
                    revision_cue = _rev_m.group(1).lower()
                    _date_m = re.search(
                        r"\b(January|February|March|April|May|June|July|August|"
                        r"September|October|November|December)\s+(\d{1,2})\b",
                        sentence)
                    if _date_m:
                        revision_date = f"{_date_m.group(1)} {_date_m.group(2)}"
            # v1.8.7: the benchmark is part of the identity — two
            # scores on different benchmarks are different claims,
            # even for the same model (the run-11 table rows all share
            # the key "generic|percentage|score|||fable-5-2" and
            # collapse into one benchmark-mismatch group). The
            # benchmark slug rides in the ctx slot, ahead of any
            # context numbers.
            # Subject-attribution build 2026-12-08: the respectively
            # pair's own benchmark wins — it is named in the sentence
            # itself ("... respectively on the Open Universal Arabic
            # ASR Leaderboard"), ahead of any carried benchmark.
            if _resp_bench:
                benchmark = _resp_bench
            # Subject-attribution build 2026-12-08 (guard G2): a
            # benchmark is not an owner. If the subject slug equals
            # the benchmark slug, or the subject display is a phrase
            # of the benchmark name (or vice versa), the subject IS
            # the benchmark — clear it ("fleurs" owned the 2.99%
            # FLEURS average; "asr-leaderboard" owned the 19.96% /
            # 22.29% Arabic figures).
            if subject_slug and benchmark:
                _bench_slug = re.sub(r"[^a-z0-9]+", "-", benchmark.lower()).strip("-")
                _subj_low = subject_display.lower()
                _bench_low = benchmark.lower()
                if (subject_slug == _bench_slug
                        or re.search(r"\b" + re.escape(_subj_low) + r"\b", _bench_low)
                        or re.search(r"\b" + re.escape(_bench_low) + r"\b", _subj_low)):
                    subject_slug, subject_display = "", ""
                    _owner_evidence = ""
            bench_slug = re.sub(r"[^a-z0-9]+", "-", benchmark.lower()).strip("-") if benchmark else ""
            # v1.8.8, Fix 1: two more identity dimensions ride in the
            # ctx slot. "rel" — the number is a RELATIVE delta ("22%
            # less per task"), not an absolute rate ("92% of tasks"):
            # a delta and a rate are different claims even when they
            # share a metric. "plan" — a currency amount that IS a
            # subscription plan's price ("the $19.99 plan") is a
            # different claim role from a per-unit price ("$8 input").
            # Both markers read the words immediately after the number
            # (within 12 chars), so a later sentence's wording never
            # re-qualifies this one.
            # v1.8.9 (run-20 gap 12): the direction rides with the
            # rel marker as a separate claim field, NOT in the key —
            # the pinned test contract (v1.8.8) keys relative deltas
            # as bare "rel" ("generic|percentage|speed|nodes=30;
            # turns=200;rel||unstated"). "25% cheaper per token" and
            # "50% more per token" are opposite directions of the
            # same metric and pooled into one false conflict as bare
            # "rel", so the compare partitions mixed-direction rel
            # groups by rel_direction instead (see _part_key below).
            # Synonyms normalize: less/lower/cheaper/fewer/smaller/
            # slower/worse/below -> down; more/higher/costlier/
            # greater/faster/better/above -> up. Same-direction
            # deltas ("32% lower" vs "17% lower") still share a key
            # and compare, which is what gap 8 needs.
            rel_marker = ""
            rel_direction = ""
            if num.get("unit") == "percent":
                after_num = sentence[num["end"]:num["end"] + 12]
                rel_m = re.match(
                    r"\s*[+−-]?\s*(less|more|fewer|higher|lower|above|below|cheaper|costlier|greater|smaller|faster|slower|better|worse)\b",
                    after_num, re.I)
                if rel_m:
                    rel_marker = "rel"
                    rel_direction = ("down" if rel_m.group(1).lower() in
                                     ("less", "fewer", "lower", "below", "cheaper",
                                      "smaller", "slower", "worse")
                                     else "up")
            plan_marker = ""
            if num.get("currency"):
                after_num = sentence[num["end"]:num["end"] + 12]
                if re.match(r"\s*plan\b", after_num, re.I):
                    plan_marker = "plan"
            # RC11 (run-27 gap 1): a latency kind marker — chassis
            # control latency (78%) and whole-vehicle latency (54%
            # vs 50%) are different measurements and must not pool.
            # "whole-vehicle", "overall vehicle" and "average
            # vehicle" are the same kind.
            lat_marker = ""
            if family == "latency":
                _clause = sentence[max(0, num["start"] - 60):num["end"] + 40]
                if re.search(r"\bchassis\b", _clause, re.I):
                    lat_marker = "lat=chassis"
                elif re.search(r"\b(?:whole-vehicle|whole vehicle|overall vehicle|average vehicle|vehicle control)\b",
                               _clause, re.I):
                    lat_marker = "lat=vehicle"
            # Gaps build 2026-12-10 (Fix 1): a word error rate is
            # always on a language AND an evaluation setting — an
            # English 5.22% and a long-form 8.20% are different
            # claims even when they share a benchmark and an owner
            # (the subject build's one claims-lost item: both pooled
            # under one bench-less key and routed to clarification).
            # Language rides as lang=<slug>, read off the whole
            # sentence: a sentence states one measurement's language,
            # and two distinct languages is ambiguous (marker off).
            # Mandarin/Cantonese collapse over Chinese first.
            # Setting rides as setting=long-form|short-form, read
            # off the number's own comma-segment plus any earlier
            # segment that does not end with a number — a prose
            # continuation ("across six long-form English datasets,
            # at 7.77% and 8.20% ...") counts, a completed "Label
            # value" list item ("Open ASR Leaderboard English
            # 5.22, ... Long-form 8.20") does not lend its setting
            # to a later item. A later segment's setting belongs to
            # that item, never this number. WER only — scores do
            # not get these markers (Arch to rule on extending
            # them); the merge's subject-tolerant corroboration
            # keys on the same ctx slot, so a marker split is a
            # real split, not a display change.
            lang_marker = ""
            setting_marker = ""
            if family == "word error rate":
                _langs = {w.lower() for w in
                          _GENERIC_LANGUAGE_RE.findall(sentence)}
                if "chinese" in _langs and _langs & {"mandarin", "cantonese"}:
                    _langs.discard("chinese")
                if len(_langs) == 1:
                    lang_marker = f"lang={next(iter(_langs))}"
                _segs = sentence.split(",")
                _seg_idx = 0
                _pos = 0
                for _i, _seg in enumerate(_segs):
                    _end = _pos + len(_seg)
                    if _pos <= num["start"] < _end:
                        _seg_idx = _i
                        break
                    _pos = _end + 1
                _found_settings = set()
                for _i, _seg in enumerate(_segs):
                    if _i > _seg_idx:
                        break
                    if _i < _seg_idx and re.search(r"\d\s*$", _seg.strip()):
                        continue
                    _low = _seg.lower()
                    if "long-form" in _low or "long form" in _low:
                        _found_settings.add("long-form")
                    if "short-form" in _low or "short form" in _low:
                        _found_settings.add("short-form")
                if len(_found_settings) == 1:
                    setting_marker = f"setting={next(iter(_found_settings))}"
            ctx_parts = ([f"bench={bench_slug}"] if bench_slug else []) + \
                ([f"effort={effort}"] if effort else []) + \
                [p for p in (ctx_key, rel_marker, plan_marker, lat_marker,
                             lang_marker, setting_marker) if p]
            ctx_key = ";".join(ctx_parts)
            denom_key = ""
            if family == "cost" and denominator:
                dlow = denominator.lower()
                if dlow.startswith("per"):
                    # v1.8.9 (run-20 gap 8): "per task than", "per
                    # completed task" and "per task" are the same
                    # denominator — the unit is the last known
                    # per-unit word in the phrase ("task", "token",
                    # "run", "test", "million"); adjectives
                    # ("completed") and trailing comparators ("than")
                    # drop out, or the same 32% mints under three
                    # different keys and never compares. No known
                    # unit ("per LPE exploit") keeps the full slug.
                    _words = re.findall(r"[a-z]+", dlow)
                    _unit = next((w for w in reversed(_words)
                                  if w in ("task", "token", "run", "test", "million")), "")
                    denom_key = (f"per-{_unit}" if _unit else
                                 re.sub(r"[^a-z0-9]+", "-", dlow).strip("-"))
                elif dlow in ("input", "output", "cached", "batch",
                              "batch-input", "batch-output",
                              "fast-input", "fast-output"):
                    denom_key = re.sub(r"[^a-z0-9]+", "-", dlow).strip("-")
            role = _generic_role(num)
            # v1.8.10b-first-party-rc10c (item 1): a from-to endpoint
            # rides on the claim, the same way the benchmark inline
            # pass marks one — "before" for the from-value, "after"
            # for the to-value — so the compare knows the pair is a
            # trajectory, not two point claims. A number in no pair
            # stays unmarked ("").
            endpoint = _generic_fromto_endpoint(
                sentence, num["start"], num["end"])
            label = _GENERIC_FAMILY_LABELS.get(family, family)
            if benchmark:
                label = f"{benchmark} {label}"
            if denominator and family == "cost":
                label = f"{label} ({denominator})"
            if subject_display:
                label = f"{label} — {subject_display}"
            year_m = _GENERIC_YEAR_RE.search(sentence)
            context = "; ".join(
                p for p in [ctx_display, denominator] if p
            )
            claims.append({
                "entity_key": f"generic|{role}|{family}|{ctx_key}|{denom_key}|{subject_slug or 'unstated'}",
                "entity_label": label,
                "numeric_value": float(num["value"]),
                "unit": num["unit"],
                "raw_value": num["raw"],
                "version": "",
                "shot_count": None,
                "variant": "",
                "claim_kind": "generic_quantitative",
                "subject": subject_slug,
                "subject_display": subject_display,
                # Subject-attribution build 2026-12-08 (Arch's brief):
                # the owner is the subject slug, or "unclear" when no
                # path bound the number to a system; the evidence is
                # the text that supports the binding.
                "owner": subject_slug or "unclear",
                "owner_evidence": _owner_evidence,
                "owner_clear": bool(subject_slug),
                "metric": family,
                "benchmark": benchmark,
                "context": context,
                "context_numbers": ctx_key,
                "denominator": denominator,
                "rel_direction": rel_direction,
                "qualifier": qualifier,
                "endpoint": endpoint,
                "time": year_m.group(0) if year_m else "",
                "attribution": attribution,
                "span": sentence.strip()[:200],
                "effort": effort,
                "rank": rank,
                "revision": revision,
                "revision_cue": revision_cue,
                "revision_date": revision_date,
            })
            prev_subject = (subject_slug, subject_display)
            prev_num = num
    # v1.8.9 (run-20 gap 11): multiplier / speed-ratio claims — minted
    # by their own pass (the number loop drops multipliers by design),
    # so a headline "three times faster" is a claim the speed-ratio
    # check can catch instead of invisible prose.
    claims.extend(_generic_multiplier_claims(sentences))
    # v1.8.9 (run-20 follow-on 1): headline figures — the doc's own
    # headline states figures the publisher chose to lead with. The
    # Source line stays dropped as a sentence source (gap-8); only the
    # quoted title span is read, and only by the two targeted passes
    # in _headline_figures, so a headline figure surfaces as bias
    # signal, never as a fact.
    _headline = _headline_title(text, source_name)
    if _headline:
        claims.extend(_headline_figures(_headline))
    # v1.8.7 table-row generic claims: a list-item benchmark row whose
    # benchmark is NOT in the mapped entity map (FrontierCode, CVE
    # Rediscovery, OSWorld, Terminal-Bench-Science) still states model
    # scores — mint them as generic score claims with the benchmark
    # name and the model subject, so the headline numbers surface
    # instead of vanishing. Mapped benchmarks are handled by the
    # mapped table-row pass; this pass only covers the unmapped ones.
    # v1.8.10b (RC10b, run-26 gap 5): a claim upgraded by one row
    # entry must not be upgraded again by another entry with the
    # same value — a pipe table repeats values in one row (SWE-Atlas
    # QA: 73.4 twice, for Grok 4.7 and Muse Wonder), and the old
    # value+span match let the second entry steal the first's
    # upgrade, losing a model. An already-upgraded claim is skipped,
    # so the second entry mints fresh with its own subject.
    _upgraded_claim_ids = set()
    for row in table_rows:
        if row["benchmark_key"]:
            continue
        bench = row["benchmark_name"]
        if not bench:
            continue
        subject = row["model_slug"]
        # The sentence loop may already have minted this score from
        # the same row (with the benchmark unnamed and the subject
        # unstated — "WANDR" is all-caps, not a CamelCase benchmark,
        # and the model token sits before the number). Upgrade that
        # claim's subject/benchmark instead of minting a duplicate.
        bench_slug = re.sub(r"[^a-z0-9]+", "-", bench.lower()).strip("-")
        upgraded = False
        for c in claims:
            if id(c) in _upgraded_claim_ids:
                continue
            # v1.8.8: the sentence-loop span keeps the leading list
            # bullet ("- CVE Rediscovery: ...") while _parse_table_rows
            # returns the line without it — compare with the bullet
            # stripped on both sides, or the upgrade never fires and
            # the row mints a duplicate claim (the run-11 89.6%
            # double-mint: vulnerabilities AND score/bench).
            if c["numeric_value"] == float(row["value"]) and \
                    re.sub(r"^[-•*]\s+", "", c.get("span", "").strip())[:200] == row["line"][:200]:
                c["subject"] = subject
                c["subject_display"] = row["model_display"]
                # Subject-attribution build 2026-12-08: the upgrade
                # re-binds the owner with the subject — the row label
                # is the supporting text.
                c["owner"] = subject or "unclear"
                c["owner_evidence"] = row["line"][:200]
                c["owner_clear"] = bool(subject)
                c["benchmark"] = bench
                # v1.8.8: the upgrade changes the identity, so the
                # metric field must change with it — the sentence loop
                # may have minted this as "vulnerabilities" (the list
                # rule's first cue is the "CVE" in the row label)
                # while the key now says score.
                c["metric"] = "score"
                # v1.8.10b (RC10b, run-26 gap 5): the role rides in
                # the key, so the upgrade must use the same role the
                # fresh-mint path below uses — and the same rule the
                # sentence loop's _generic_role uses: a non-integer
                # bare decimal is a measurement, an integer-valued
                # bare decimal is a task count. The old hardcoded
                # "percentage" relabelled bare pipe-table values
                # (CellCog 50.0) and bare colon-row values (DeepSWE
                # 75.7) as percentages, and the old dotted-means-
                # measurement rule split 50.0 (task_count in prose)
                # from 50.0 (measurement in the table) so the same
                # figure never aligned.
                _bare = not row["raw"].endswith("%")
                _role = ("measurement"
                         if "." in row["raw"] and float(row["value"]) != int(row["value"])
                         else "task_count") if _bare else "percentage"
                c["entity_key"] = (
                    f"generic|{_role}|score|bench={bench_slug}||{subject or 'unstated'}")
                c["entity_label"] = f"{bench} score — {row['model_display']}"
                _upgraded_claim_ids.add(id(c))
                upgraded = True
                break
        if upgraded:
            continue
        # v1.8.8 r2: a bare row value ("- DeepSWE v1.1: 75.7") is a
        # measurement (non-integer bare decimal) or a task count
        # (bare integer, or an integer-valued bare decimal like
        # 50.0 — the same rule _generic_role uses, so a table 50.0
        # and a prose 50.0 share a key and align), not a percentage
        # — the role rides in the key so it never lumps with a
        # percentage claim of the same value.
        bare = not row["raw"].endswith("%")
        role = ("measurement"
                if "." in row["raw"] and float(row["value"]) != int(row["value"])
                else "task_count") if bare else "percentage"
        label = f"{bench} score — {row['model_display']}"
        claims.append({
            "entity_key": f"generic|{role}|score|bench={bench_slug}||{subject or 'unstated'}",
            "entity_label": label,
            "numeric_value": float(row["value"]),
            "unit": "count" if bare else "percent",
            "raw_value": row["raw"],
            "version": "",
            "shot_count": None,
            "variant": "",
            "claim_kind": "generic_quantitative",
            "subject": subject,
            "subject_display": row["model_display"],
            "metric": "score",
            "benchmark": bench,
            "context": "",
            "context_numbers": "",
            "denominator": "",
            "qualifier": "",
            "time": "",
            "attribution": doc_attribution,
            "span": row["line"][:200],
        })
        # v1.8.10b-first-party-rc10c (item 7): a fresh-minted claim
        # is owned by its row entry, exactly like an upgraded one.
        # Without this, a row that repeats a value (SWE-Atlas QA:
        # 73.4 for Grok 4.7 AND Muse Wonder) lost a subject — the
        # first entry fresh-minted Grok's claim, and the second
        # entry's upgrade scan found that just-minted claim (same
        # value, same span) and overwrote its subject to Muse's, so
        # extraction yielded only Muse's 73.4. Registering the mint
        # makes the second entry mint its own claim instead.
        _upgraded_claim_ids.add(id(claims[-1]))
    # Subject-attribution build 2026-12-08: every generic claim
    # carries an owner. The sentence loop sets it directly; the
    # multiplier, headline, and table-row passes mint with a subject
    # only, so fill theirs in here from the subject (or "unclear").
    # The span is the supporting text for those paths.
    for c in claims:
        if "owner" not in c:
            c["owner"] = c.get("subject", "") or "unclear"
            c["owner_evidence"] = (c.get("span", "") or "")[:200]
            c["owner_clear"] = bool(c.get("subject", ""))
    # Anaphora split (RC11 contract fix, R29-01): "Both models
    # scored 76.4" is two claims, one per antecedent model.
    return _split_both_models_claims(claims, text)


def _generic_unique_entry(key: str, label: str, doc_name: str, claim: Dict,
                          variant: str = "", note: str = "") -> Dict:
    """A unique_claims entry for a generic quantitative claim, carrying
    the Arch fields (span, metric, benchmark, context, qualifier, time,
    attribution) so the caller can see what the figure is, not just
    that it is unique."""
    entry = {
        "entity_key":   key,
        "entity_label": label,
        "found_in":     doc_name,
        "value":        claim["numeric_value"],
        "unit":         claim["unit"],
        "raw":          claim["raw_value"],
        "variant":      variant,
        "claim_kind":   "generic_quantitative",
        "metric":       claim.get("metric", ""),
        "benchmark":    claim.get("benchmark", ""),
        "context":      claim.get("context", ""),
        "qualifier":    claim.get("qualifier", ""),
        "time":         claim.get("time", ""),
        "attribution":  claim.get("attribution", ""),
        "span":         claim.get("span", ""),
    }
    if claim.get("denominator"):
        entry["denominator"] = claim["denominator"]
    if claim.get("endpoint"):
        entry["endpoint"] = claim["endpoint"]
    if claim.get("effort"):
        entry["effort"] = claim["effort"]
    if claim.get("rank") is not None:
        entry["rank"] = claim["rank"]
    if claim.get("revision"):
        entry["revision"] = True
        entry["revision_cue"] = claim.get("revision_cue", "")
        entry["revision_date"] = claim.get("revision_date", "")
    if note:
        entry["note"] = note
    return entry


def _headline_weighting(headline_entries: List[Dict], doc_name_fn) -> List[Dict]:
    """Headline-position figures (v1.8.9, run-20 follow-on 1): per doc,
    the headline (title) and the figures it states, each marked
    from_headline + low info weight + bias role. A headlined figure is
    bias/audience signal — which number the publisher chose to lead
    with — not a factual claim: it never aligns, conflicts, or counts
    as a unique, and the body claim for the same figure is untouched
    (a doc is not punished for headlining its own lead fact)."""
    by_doc: Dict[int, List[Dict]] = {}
    for e in headline_entries:
        by_doc.setdefault(e["doc_idx"], []).append(e["claim"])
    out: List[Dict] = []
    for doc_idx in sorted(by_doc):
        claims = by_doc[doc_idx]
        figures = []
        for c in claims:
            fig: Dict = {
                "entity_key": c["entity_key"],
                "entity_label": c.get("entity_label", ""),
                "kind": ("multiplier" if c.get("multiplier") is not None
                         else "score"),
                "value": float(c["numeric_value"]),
                "unit": c.get("unit", ""),
                "subject": c.get("subject", ""),
                "subject_display": c.get("subject_display", ""),
                "benchmark": c.get("benchmark", ""),
                "from_headline": True,
                "info_weight": "low",
                "signal_role": "bias",
                "span": c.get("span", ""),
            }
            if c.get("multiplier") is not None:
                fig["multiplier_direction"] = c.get("multiplier_direction", "")
                fig["assertion_status"] = c.get("assertion_status", "asserted")
                fig["baseline"] = c.get("multiplier_baseline", "")
                fig["baseline_display"] = c.get("multiplier_baseline_display", "")
            figures.append(fig)
        out.append({
            "source": doc_name_fn(doc_idx),
            "headline": claims[0].get("headline", ""),
            "figures": figures,
            "note": ("Headline figures are bias/audience signal — which number the "
                     "publisher chose to lead with — weighted low for information "
                     "quality. They are never counted as factual agreement, and the "
                     "body claim for the same figure is unaffected."),
        })
    return out


def _speed_ratio_checks(multiplier_entries: List[Dict],
                        doc_claims: List[List[Dict]],
                        doc_name_fn) -> List[Dict]:
    """Group mentions by assertion and retain their sources. Compare declared
    effort tiers first. The provisional tolerance describes numerical distance
    from a claim; it cannot verify the claim or the underlying measurements.
    """
    ordered = sorted(multiplier_entries,
                     key=lambda e: bool(e["claim"].get("from_headline")))
    groups = {}
    for entry in ordered:
        claim = entry["claim"]
        key = (claim.get("subject", ""), claim.get("multiplier_baseline", ""),
               float(claim["numeric_value"]), claim.get("multiplier_direction", ""), claim.get("assertion_status"))
        groups.setdefault(key, []).append(entry)
    durations: Dict[Tuple[str, str], List[Dict]] = {}
    for doc_idx, claims in enumerate(doc_claims):
        for c in claims:
            if c.get("metric") != "duration" or not c.get("subject"):
                continue
            unit = (c.get("unit") or "").lower()
            if unit in ("minutes", "minute"):
                minutes = float(c["numeric_value"])
            elif unit in ("hours", "hour"):
                minutes = float(c["numeric_value"]) * 60.0
            elif unit in ("seconds", "second"):
                minutes = float(c["numeric_value"]) / 60.0
            else:
                continue
            durations.setdefault((c["subject"], c.get("effort", "")), []).append({
                "minutes": minutes, "document_index": doc_idx,
                "source": doc_name_fn(doc_idx),
                "span": c.get("span", ""),
            })

    def _fmt_ratio(r: float) -> str:
        return f"{r:.1f}x" if r < 10 else f"{r:.0f}x"

    checks: List[Dict] = []
    for mentions in groups.values():
        e = mentions[0]
        claim = e["claim"]
        subject = claim.get("subject", "")
        baseline = claim.get("multiplier_baseline", "")
        claimed = float(claim["numeric_value"])
        direction = claim.get("multiplier_direction", "faster")
        entry: Dict = {
            "entity_key": claim["entity_key"],
            "entity_label": claim.get("entity_label", ""),
            "multiplier": claimed,
            "multiplier_direction": direction,
            "subject": subject,
            "subject_display": claim.get("subject_display", ""),
            "baseline": baseline,
            "baseline_display": claim.get("multiplier_baseline_display", ""),
            "qualifier": claim.get("qualifier", ""),
            "source": doc_name_fn(e["doc_idx"]),
            "span": claim.get("span", ""),
            "from_headline": bool(claim.get("from_headline")),
            "info_weight": claim.get("info_weight", "low"),
            "signal_role": claim.get("signal_role", "bias"),
            "mentions": [{"document_index": m["doc_idx"], "source": doc_name_fn(m["doc_idx"]),
                          "sentence_index": m["claim"].get("sentence_index"),
                          "expression_offset_in_sentence": m["claim"].get("expression_offset_in_sentence"),
                          "location": "headline" if m["claim"].get("from_headline") else "body",
                          "span": m["claim"].get("mention_span", m["claim"].get("span", "")), "expression": m["claim"].get("raw_value")}
                         for m in mentions],
            "tolerance_percent": 25,
            "pairings": [],
            "verdict": "uncheckable",
            "note": "",
        }
        subj_durs = {eff: ds for (s, eff), ds in durations.items() if s == subject}
        base_durs = {eff: ds for (s, eff), ds in durations.items() if s == baseline}
        entry["assertion_status"] = claim.get("assertion_status", "asserted")
        # Gaps build 2026-12-10 (run-41 gap 2): a non-speed multiplier
        # ("4x more accurate", "2.8x launch token volume") is not a
        # speed claim — no measured durations apply to it, so the
        # duration checks below would misreport it as missing
        # evidence. It stands unchecked, not confirmed, with the
        # right reason named.
        if claim.get("metric", "speed") != "speed":
            entry["note"] = (
                f"This multiplier is not a speed claim (it is a "
                f"{claim.get('metric', 'multiplier')} multiplier) — no "
                f"measured durations apply to it, so there is nothing "
                f"to check it against. Uncheckable, not confirmed."
            )
            checks.append(entry)
            continue
        if entry["assertion_status"] != "asserted" or (subject and subject == baseline):
            entry["note"] = "No affirmative comparison between two distinct models to assess."
            checks.append(entry)
            continue
        if not subject or not baseline:
            entry["note"] = (
                "Multiplier states no measured baseline to check against — "
                "a headline figure with nothing behind it. Uncheckable, "
                "not confirmed."
            )
            checks.append(entry)
            continue
        if not subj_durs or not base_durs:
            missing = []
            if not subj_durs:
                missing.append(claim.get("subject_display") or subject)
            if not base_durs:
                missing.append(claim.get("multiplier_baseline_display") or baseline)
            entry["note"] = (
                f"No measured task durations found for {', '.join(missing)} — "
                "the multiplier stands unchecked, not confirmed."
            )
            checks.append(entry)
            continue
        for s_eff, s_list in sorted(subj_durs.items()):
            for b_eff, b_list in sorted(base_durs.items()):
                samples = {"subject_samples": s_list, "baseline_samples": b_list}
                scope = ("effort_unspecified" if not s_eff or not b_eff else
                         "same_effort" if s_eff == b_eff else "cross_effort")
                pair = dict(subject_tier=s_eff or "unstated", baseline_tier=b_eff or "unstated",
                            comparison_scope=scope, claimed_ratio=claimed, **samples)
                # Without a workload identifier it is unsafe to choose among distinct durations.
                sv = {d["minutes"] for d in s_list}
                bv = {d["minutes"] for d in b_list}
                if len(sv) != 1 or len(bv) != 1 or min(sv | bv) <= 0 or claimed <= 0:
                    pair["verdict"] = "insufficient_or_ambiguous_measurements"
                else:
                    sm, bm = next(iter(sv)), next(iter(bv))
                    ratio = bm / sm if direction == "faster" else sm / bm
                    deviation = 100 * abs(ratio - claimed) / claimed
                    pair.update(subject_minutes=sm, baseline_minutes=bm, measured_ratio=round(ratio, 6),
                                deviation_percent=round(deviation, 4),
                                within_tolerance={str(t): deviation <= t + 1e-10 for t in (10, 15, 25, 30)})
                    pair["verdict"] = ("within_tolerance" if pair["within_tolerance"]["25"]
                                       else "outside_tolerance")
                entry["pairings"].append(pair)
        entry["pairings"].sort(key=lambda p: p["comparison_scope"] != "same_effort")
        comparable = [p for p in entry["pairings"] if p["comparison_scope"] == "same_effort"]
        verdicts = {p["verdict"] for p in comparable}
        entry["verdict"] = ("no_same_effort_pair" if not comparable else
                            next(iter(verdicts)) if len(verdicts) == 1 else "mixed")
        entry["note"] = ("The 25% tolerance is a provisional arithmetic heuristic. The summary uses "
                         "only matched effort tiers. Workload equivalence and source independence "
                         "require review. Cross-effort measurements are context only.")
        checks.append(entry)
    return checks


def _separability_report(doc_claims: List[List[Dict]],
                         doc_name_fn) -> List[Dict]:
    """Statistical separability (v1.8.9, run-20 gap 14): a stated
    uncertainty against ranked scores on the same benchmark. When a
    source states a margin (Vals ±0.94pp) and two ranked scores sit
    inside each other's margin (Neon 70.87 #2 vs Fable 71.31 #1, gap
    0.44; vs Sonnet 70.85 #3, gap 0.02), the rank is not separable —
    the order is inside the noise. Only STATED margins are ever used;
    no margin is invented. The layers are stacked, not collapsed:
    each score carries its value, stated rank (or null when the
    source states none), and source; each pair carries its gap and
    its own verdict; the entry verdict is per-pair, so a group can
    be mixed. The Sieve offers the options — the human chooses which
    source direction to trust."""
    scores_by_bench: Dict[str, List[Dict]] = {}
    unc_by_bench: Dict[str, List[Dict]] = {}
    for doc_idx, claims in enumerate(doc_claims):
        for c in claims:
            # v1.8.9 (follow-on 1): a headline figure is bias signal,
            # not a body score — it never joins a separability group.
            if c.get("from_headline"):
                continue
            bench = c.get("benchmark", "")
            if not bench:
                continue
            slug = re.sub(r"[^a-z0-9]+", "-", bench.lower()).strip("-")
            if c.get("metric") in _SCORE_FAMILIES and c.get("unit") == "percent":
                scores_by_bench.setdefault(slug, []).append({
                    "subject": c.get("subject", ""),
                    "subject_display": c.get("subject_display", ""),
                    "value": float(c["numeric_value"]),
                    "rank": c.get("rank"),
                    "source": doc_name_fn(doc_idx),
                    "span": c.get("span", ""),
                    "benchmark": bench,
                })
            elif c.get("metric") == "uncertainty":
                unc_by_bench.setdefault(slug, []).append({
                    "value": float(c["numeric_value"]),
                    "subject": c.get("subject", ""),
                    "subject_display": c.get("subject_display", ""),
                    "source": doc_name_fn(doc_idx),
                    "span": c.get("span", ""),
                    "benchmark": bench,
                })
    report: List[Dict] = []
    for slug, scores in scores_by_bench.items():
        subjects = {s["subject"] for s in scores if s["subject"]}
        if len(subjects) < 2:
            continue
        uncs = unc_by_bench.get(slug, [])
        if not uncs:
            continue
        margins = sorted({u["value"] for u in uncs})
        margin = margins[-1]
        bench_display = scores[0]["benchmark"]
        pairs = []
        ordered = sorted(scores, key=lambda s: -s["value"])
        # The same figure reported by several sources (Neon 70.9 in
        # three docs) would otherwise repeat the same pair once per
        # reporting source — dedupe by (subject, value) on each side,
        # first occurrence wins; the scores list above still stacks
        # every source's report.
        seen_pairs = set()
        for i, hi in enumerate(ordered):
            for lo in ordered[i + 1:]:
                # Same model at different precision (Neon 70.87 vs
                # Neon 70.9, four sources) is one figure reported
                # four ways, not two ranks — a pair is only a rank
                # comparison between DIFFERENT subjects.
                if hi["subject"] and hi["subject"] == lo["subject"]:
                    continue
                pair_key = (hi["subject"], hi["value"],
                            lo["subject"], lo["value"])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                gap = round(hi["value"] - lo["value"], 5)
                separable = gap >= margin
                pairs.append({
                    "higher": {"subject": hi["subject"],
                               "subject_display": hi["subject_display"],
                               "value": hi["value"], "rank": hi["rank"],
                               "source": hi["source"]},
                    "lower": {"subject": lo["subject"],
                              "subject_display": lo["subject_display"],
                              "value": lo["value"], "rank": lo["rank"],
                              "source": lo["source"]},
                    "gap": gap,
                    "separable": separable,
                    "note": (
                        f"Gap {gap}pp vs stated margin ±{margin}pp — "
                        f"{'separable' if separable else 'NOT separable: the order is inside the margin'}."
                    ),
                })
        verdicts = {p["separable"] for p in pairs}
        verdict = ("separable" if verdicts == {True}
                   else "not_separable" if verdicts == {False} else "mixed")
        not_sep = [p for p in pairs if not p["separable"]]
        note = (
            f"{bench_display}: stated uncertainty ±{margin}pp"
            + (f" (multiple stated margins {margins} — widest used)"
               if len(margins) > 1 else "")
            + f". {len(not_sep)} of {len(pairs)} ranked pair(s) sit inside "
            "the margin — those ranks are not separable. The layers are "
            "stacked below (score + stated rank + uncertainty + source); "
            "choose which source direction to trust. The Sieve does not "
            "collapse them to one verdict."
        )
        report.append({
            "benchmark": slug,
            "benchmark_display": bench_display,
            "uncertainty": margin,
            "uncertainty_sources": [
                {"source": u["source"], "value": u["value"],
                 "span": u["span"]} for u in uncs],
            "scores": ordered,
            "pairs": pairs,
            "verdict": verdict,
            "note": note,
        })
    return report


# ── Temporal before→after pairs (v1.8.9 correction, Fix 1) ────────────────
# Two values that are the endpoints of ONE before→after trajectory
# described in a source sentence are not two measurements of the same
# state, so they must never conflict with each other — Nov 9: Sonnet
# 4.6 "from 0.330 at baseline to 0.641 with memory plus refined
# instruction" and "barely moved (0.330 to 0.364) until prompted ...
# which took it to 0.641" are the same pair (baseline 0.330, prompted
# 0.641), not a 0.311 discrepancy. The detector is deliberately
# narrow: a compared entry's span must contain BOTH compared values
# as numbers AND a transition cue. A span that merely mentions one
# endpoint, or a plain disagreement ("scored 0.641" vs "scored
# 0.400"), never fires. A "ranged from X to Y" span is a range, not a
# trajectory, and is excluded.
_TEMPORAL_CUE_RES = (
    re.compile(r"\bbaseline\b", re.I),
    re.compile(r"\btook (?:it|them|him|her) to\b", re.I),
    re.compile(r"\buntil\b", re.I),
    re.compile(r"\b(?:rose|increased|went|moved|jumped|climbed|grew|improved|"
               r"doubled|nearly doubled)\b[^.!?\n]{0,120}?\bfrom\b[^.!?\n]{0,120}?\bto\b",
               re.I),
    re.compile(r"\bfrom\b[^.!?\n]{0,120}?\bat baseline\b[^.!?\n]{0,60}?\bto\b", re.I),
    re.compile(r"\bbefore\b[^.!?\n]{0,80}?\bafter\b", re.I),
)
_TEMPORAL_RANGE_EXCLUSION_RE = re.compile(
    r"\brang(?:e|ed|ing)\b[^.!?\n]{0,40}?\bfrom\b", re.I)
_TEMPORAL_NUMBER_RE = re.compile(r"(?<!\d)\d[\d,]*\.?\d*")


def _temporal_comparison(key: str, entries: List[Dict], val_objs: List[Dict],
                         variant: str, doc_name_fn) -> Optional[Dict]:
    """Return a temporal-comparison entry when the compared values are
    the two endpoints of one before→after trajectory, else None.

    *entries* are the compared claims (one value per doc after modal
    selection for generic groups); *val_objs* are their value objects
    with sources. Requires exactly two distinct compared values, and
    at least one compared entry's span to contain both values plus a
    transition cue. Before/after order follows first occurrence in
    the earliest satisfying span.
    """
    values = sorted({e["claim"]["numeric_value"] for e in entries})
    if len(values) != 2:
        return None
    low, high = values
    evidence: List[Dict] = []
    for e, vo in zip(entries, val_objs):
        span = e["claim"].get("span", "") or vo.get("span", "") \
            or e["claim"].get("context", "")
        if not span:
            continue
        nums = set()
        for m in _TEMPORAL_NUMBER_RE.finditer(span):
            try:
                nums.add(float(m.group(0).replace(",", "")))
            except ValueError:
                continue
        if low not in nums or high not in nums:
            continue
        if _TEMPORAL_RANGE_EXCLUSION_RE.search(span):
            continue
        if not any(cue.search(span) for cue in _TEMPORAL_CUE_RES):
            continue
        evidence.append({"source": vo["source"], "span": span})
    if not evidence:
        return None
    first_span = evidence[0]["span"]
    positions = {}
    for v in (low, high):
        best = None
        for m in _TEMPORAL_NUMBER_RE.finditer(first_span):
            try:
                if float(m.group(0).replace(",", "")) == v:
                    best = m.start()
                    break
            except ValueError:
                continue
        positions[v] = best if best is not None else 1 << 30
    before_val = low if positions[low] <= positions[high] else high
    after_val = high if before_val == low else low
    by_value = {}
    for vo in val_objs:
        by_value.setdefault(vo["value"], vo)
    entry: Dict = {
        "entity_key": key,
        "entity_label": entries[0]["claim"]["entity_label"],
        "before": {"value": before_val,
                   "source": by_value[before_val]["source"],
                   "raw": by_value[before_val]["raw"]},
        "after": {"value": after_val,
                  "source": by_value[after_val]["source"],
                  "raw": by_value[after_val]["raw"]},
        "values": val_objs,
        "variant": variant,
        "evidence_spans": evidence,
        "note": (
            f"Before→after pair: {before_val} at baseline → {after_val} "
            "after the stated change — the two values are the endpoints "
            "of one trajectory described in the source span(s), not two "
            "measurements of the same state. Not a conflict and not an "
            "alignment of equal values."
        ),
    }
    if entries and entries[0]["claim"].get("claim_kind") == "generic_quantitative":
        entry["claim_kind"] = "generic_quantitative"
    return entry


def compare_documents(analyzed_docs: List[Dict]) -> Dict:
    """Cross-reference numeric claims across multiple documents.

    Each item in *analyzed_docs* must have at minimum::

        { "text": str, "source_name": str }   # source_name optional

    Returns::

        {
          "doc_count":         int,
          "shared_claims":     [...],   # same entity in 2+ docs
          "shared_claims_excluded": [...], # shared entries dropped: disowned by needs_source_clarification (v1.8.10)
          "single_source_headlines": [...], # headline figures stated by exactly one doc (v1.8.10)
          "label_contradictions": [...], # a superlative label contradicted by a higher value in the group (v1.8.10)
          "unique_claims":     [...],   # entity found in only one doc
          "conflicts":         [...],   # same entity, values outside tolerance
          "alignment":         [...],   # same entity, values within tolerance
          "unit_mismatches":   [...],   # same entity, different units
          "version_mismatches": [...],  # same benchmark, different versions
          "denominator_mismatches": [...],  # same benchmark, different denominators (v1.8.10a)
          "evaluation_setting_mismatches": [...],  # same benchmark, different shot counts
          "variant_mismatches": [...],  # same benchmark, different variants (v1.8.5)
          "benchmark_mismatches": [...],  # same generic identity, different named benchmarks (v1.8.6)
          "not_comparable":     [...],   # one pricing key, several qualified identities (v1.8.8)
          "temporal_comparisons": [...], # before→after pairs, not conflicts (v1.8.9 correction)
          "needs_source_clarification": [...],  # values differ, identity incomplete — never a conflict (v1.8.8 r3, restored v1.8.9)
          "has_unresolved_comparisons": bool,  # needs_source_clarification or not_comparable non-empty (v1.8.8 r4, restored v1.8.9)
          "timeline_reconciliation": [...],  # shared-year date/precision notes
          "agreement_status":  str,     # aligned | conflicts_present | not_established
          "comparable_claims": int,     # claims that actually went through comparison
          "presence_absence_mismatches": [...],  # PRESENT vs EXPLICITLY_ABSENT
          "presence_status":   {entity_key: {doc_name: status}},
          "crude_note":        str,     # WTI/Brent note if both found
          "follow_up_sources": [...],   # gated on compared entities (v1.8.1, gap 5)
          "follow_up_trace":   [...],   # which entity + claim supports each suggestion
          "dropped_market_claims": [...],  # market entities dropped for lack of context
          "triage_summary":    str,
        }

    Presence statuses are PRESENT / EXPLICITLY_ABSENT / NOT_OBSERVED /
    UNKNOWN (empty doc text). Numeric alignment and conflicts only run
    where both sides are PRESENT; a merely-missing entity is NOT_OBSERVED
    and never becomes a conflict (Arch design note 2026-11-01).
    """
    if len(analyzed_docs) < 2:
        return {
            "statistical_documents": [],
            "doc_count":         len(analyzed_docs),
            "error":             "compare requires at least 2 documents",
            "shared_claims":     [],
            "unique_claims":     [],
            "conflicts":         [],
            "alignment":         [],
            "unit_mismatches":   [],
            "version_mismatches": [],
            "denominator_mismatches": [],
            "evaluation_setting_mismatches": [],
            "variant_mismatches": [],
            "benchmark_mismatches": [],
            "not_comparable":      [],
            "temporal_comparisons": [],
            "needs_source_clarification": [],
            "speed_ratio_checks":  [], "era_suggestions": [],
            "separability":        [],
            "revision_notes":      [],
            "headline_weighting":  [],
            "shared_dates":      [],
            "shared_years":      [],
            "unique_dates":      [],
            "timeline_reconciliation": [],
            "agreement_status":  "not_established",
            "has_unresolved_comparisons": False,
            "comparable_claims": 0,
            "presence_absence_mismatches": [],
            "presence_status":   {},
            "crude_note":        "",
            "follow_up_sources": [],
            "follow_up_trace":   [],
            "dropped_market_claims": [],
            "triage_summary":    "Insufficient documents for comparison.",
        }

    def _doc_name(idx: int) -> str:
        return analyzed_docs[idx].get("source_name", f"doc_{idx + 1}")

    # Extract claims per doc. Dropped market claims are collected per
    # doc so the caller can audit the context gate (v1.8.1, gap 3)
    # instead of silently losing the evidence.
    doc_claims: List[List[Dict]] = []
    dropped_market_claims: List[Dict] = []
    for doc_idx, doc in enumerate(analyzed_docs):
        dropped: List[Dict] = []
        if doc.get("claims") is not None:
            # RC11 (run-27 gap A5): pre-extracted claims (chunked
            # compare in app.py) — used as-is, so an over-long
            # document can be compared in chunks instead of rejected
            # at the cap. The dropped-market audit is not carried
            # through this path (accepted limitation: the per-chunk
            # drops are not re-reported here).
            base_claims = list(doc["claims"])
        else:
            base_claims = extract_numeric_claims(doc.get("text", ""), dropped_out=dropped)
            # Generic quantitative fallback (v1.8.6, P2): numbers that carry
            # a metric cue in ordinary sentences — benchmark scores, counts,
            # percentages, costs — deduped against the mapped extraction
            # above by (sentence, value), so nothing is double-counted.
            base_claims += extract_generic_quantitative_claims(
                doc.get("text", ""), _doc_name(doc_idx), base_claims)
        doc_claims.append(base_claims)
        for entry in dropped:
            dropped_market_claims.append({**entry, "source": _doc_name(doc_idx)})
    # v1.8.7 extraction coverage (Arch gate point 4): per doc, the
    # numbers the text carries vs the claims minted — a recall
    # diagnostic, counted separately from conflicts/alignment. The
    # "seen" count is the digit numbers that are not 4-digit years
    # and not version tokens; it over-counts (a number that carries
    # no metric cue is not a claim), so coverage is a floor, not a
    # precision measure — and a low floor is a recall defect, never
    # permission to fabricate a conflict.
    extraction_coverage: List[Dict] = []
    for doc_idx, doc in enumerate(analyzed_docs):
        text = doc.get("text", "")
        seen = 0
        for m in _GENERIC_DIGIT_RE.finditer(text):
            digits = m.group(2)
            if re.fullmatch(r"\d{4}", digits) and 1900 <= int(digits) <= 2099:
                continue
            if _generic_is_version(text, m.start(), m.end()):
                continue
            seen += 1
        minted = len(doc_claims[doc_idx])
        extraction_coverage.append({
            "source":         _doc_name(doc_idx),
            "numbers_seen":   seen,
            "claims_minted":  minted,
            "coverage":       round(minted / seen, 3) if seen else 1.0,
        })
    doc_dates: List[List[Dict]] = [
        extract_date_claims(doc.get("text", ""))
        for doc in analyzed_docs
    ]

    # Group all claims by canonical entity key
    entity_map: Dict[str, List[Dict]] = {}   # key → [{doc_idx, claim}]
    for doc_idx, claims in enumerate(doc_claims):
        for claim in claims:
            key = claim["entity_key"]
            entity_map.setdefault(key, []).append({"doc_idx": doc_idx, "claim": claim})

    # ── Generic-claim subject merge (v1.8.6, P2) ─────────────────────────
    # A subject-less generic claim attaches to the stated-subject group
    # with the same (family, context, denominator) identity — a doc
    # that states a figure without naming the measured system in the
    # claim's own segment is still stating that figure (\"the model
    # avoided exploiting out-of-scope services in 99.93% of tests\" is
    # GPT-6 Cyber's 99.93% when the primary names it). The VALUE
    # disambiguates when two subjects share a family (GPT-6 Cyber
    # 99.93% vs GPT-5.6 Cyber 94.49% avoidance; GPT-6 Cyber 40.3%
    # vs GPT-6 Astra 32.0% recall): an unstated entry attaches to the
    # one stated group whose values include a value within tolerance
    # of its own. Zero or two-plus matching stated groups: the entry
    # stands alone, never guessed. Moved entries are flagged
    # subject_attached so the attachment stays visible.
    def _generic_close(a: float, b: float) -> bool:
        if abs(a) < 20 and abs(b) < 20:
            return abs(a - b) <= 0.15
        if abs(a) <= 100 and abs(b) <= 100:
            # v1.8.9 (run-20 gap 2a): index scores live in 0-100
            # and adjacent ranks differ by ~1 point, so the old 2%
            # relative tolerance over-merged — a bare "Neon" AA
            # score of 61 attached to BOTH Carbon's 60 and Astra's
            # 62. Absolute 0.5 still covers rounding attachments
            # (58.6 <-> 59) while blocking adjacent-index confusion.
            # Large counts keep the relative rule (4,200 <-> 4,234
            # sessions are the same figure at different precision).
            return abs(a - b) <= 0.5
        ref = max(abs(a), abs(b)) or 1.0
        return abs(a - b) <= ref * 0.02

    def _endpoint_compatible(a: str, b: str) -> bool:
        # v1.8.10b-first-party-rc10c (item 1 follow-on): endpoint
        # compatibility for the single-source corroboration arms. A
        # plain point ("up from 36.1%") asserts the same value as
        # the from-endpoint of a pair ("from 36.1% to 80%"), so it
        # corroborates it — without this, item 1's newly-minted
        # from-values were flagged single-source even when the same
        # value was shared/aligned as a plain point in another doc
        # (the same claim listed as both corroborated and lone).
        # Before vs after stay incompatible: a baseline 47.6 and an
        # improved 47.6 are different figures (RC10a rule).
        return a == b or a == "" or b == ""

    for key in [k for k, es in entity_map.items()
                if es and es[0]["claim"].get("claim_kind") == "generic_quantitative"
                and k.endswith("|unstated")]:
        parts = key.split("|")
        if len(parts) != 6:
            continue
        prefix = "|".join(parts[:5])
        stated = {k: es for k, es in entity_map.items()
                  if k.startswith(prefix + "|") and not k.endswith("|unstated")
                  and es and es[0]["claim"].get("claim_kind") == "generic_quantitative"}
        if not stated:
            continue
        attached: List[Dict] = []
        for e in list(entity_map[key]):
            # Subject-attribution build 2026-12-08 (Arch's brief):
            # an owner-unclear claim attaches by value only when its
            # sentence is NOT ambiguous about the owner. A sentence
            # naming two or more systems ("edges out both ElevenLabs
            # Scribe v3 at 5.38% and Mistral's ... at 5.31%") never
            # attaches — that is what pinned ElevenLabs' 5.38% on
            # Mistral (5.38 vs 5.31, 0.07 apart). A sentence naming
            # zero or one system keeps the merge's unique-value
            # discipline (the 48.5% "new model" figure, the 60%
            # fewer-blocks figure). A claim with no owner field is
            # treated as unclear (fail closed).
            if e["claim"].get("owner", "unclear") == "unclear" and \
                    len(_claim_sentence_systems(e["claim"].get("span", ""))) >= 2:
                continue
            val = e["claim"].get("numeric_value")
            matches = [k for k, es in stated.items()
                       if any(_generic_close(x["claim"].get("numeric_value", 0), val)
                              for x in es)]
            if len(matches) == 1:
                target = matches[0]
                target_label = entity_map[target][0]["claim"]["entity_label"]
                e["claim"] = {**e["claim"], "entity_key": target,
                              "entity_label": target_label,
                              "subject_attached": True}
                entity_map[target].append(e)
                attached.append(e)
        if attached:
            entity_map[key] = [e for e in entity_map[key] if e not in attached]
            if not entity_map[key]:
                del entity_map[key]

    # ── Generic-claim benchmark merge (v1.8.7) ───────────────────────
    # A generic score that names no benchmark attaches to the one
    # stated-benchmark group with the same (role, family, denominator,
    # subject, non-benchmark context) identity whose values include a
    # value within tolerance — a benchmark named in one doc and unnamed
    # in another is the same claim. Zero or two-plus matching stated
    # groups: the entry stands alone, never guessed.
    def _ctx_bench(ctx: str) -> Tuple[str, str]:
        parts = [p for p in ctx.split(";") if p]
        bench = next((p[6:] for p in parts if p.startswith("bench=")), "")
        rest = ";".join(p for p in parts if not p.startswith("bench="))
        return bench, rest

    def _bench_merge_close(a: float, b: float, raw_a: str, raw_b: str) -> bool:
        # Subject-attribution build 2026-12-08: a bench-less score
        # attaches to a benched group by value — but figures stated
        # to two decimals are precise to ~0.01, so a 0.33 gap is a
        # real difference, not rounding (run 39: Whisper's 20.29%
        # attached to the Arabic 19.96% under the >=20 0.5 rule and
        # aligned as the same figure). Two-decimal figures use the
        # 0.15-point tolerance; anything else keeps _generic_close
        # (58.6 <-> 59 index rounding still attaches).
        def _two_dp(raw: str) -> bool:
            m = re.search(r"(\d+)\.(\d+)", raw or "")
            return bool(m) and len(m.group(2)) >= 2
        if _two_dp(raw_a) and _two_dp(raw_b):
            return abs(a - b) <= 0.15
        # Sub-1 figures: a 0.07 gap on a 0.3 figure is a 23%
        # difference, not rounding — the 0.37pp language-detection
        # shift attached to the 0.3pp FLEURS gap by the 0.15
        # absolute rule and wore the FLEURS label. Below 1, use the
        # 2% relative rule (exact matches still attach).
        if abs(a) < 1 and abs(b) < 1:
            return abs(a - b) <= max(abs(a), abs(b)) * 0.02
        return _generic_close(a, b)

    for key in [k for k, es in entity_map.items()
                if es and es[0]["claim"].get("claim_kind") == "generic_quantitative"]:
        parts = key.split("|")
        if len(parts) != 6:
            continue
        bench, rest = _ctx_bench(parts[3])
        if bench:
            continue
        # Identity without the benchmark: role, family, rest-ctx,
        # denominator. The subject must be COMPATIBLE (equal, or
        # unstated on either side) — a bench-less claim may also be
        # subject-less ("a 51% relative improvement"), and a benched
        # group may be subject-less while the bench-less side states
        # it. The value match below is the disambiguator, and exactly
        # one value-matching stated group is required. Ignoring the
        # subject entirely over-attaches: benchmark scores from
        # different models are numerically close (74.6 vs 75.3) and
        # would collapse into one group.
        ident = (parts[1], parts[2], rest, parts[4])
        # The key's subject part is the literal "unstated" when no
        # subject was extracted — treat that as empty, not as a
        # stated subject, or the compatibility check below never fires.
        subj = parts[5] if parts[5] != "unstated" else ""
        stated: Dict[str, List[Dict]] = {}
        for k2, es2 in entity_map.items():
            if k2 == key:
                continue
            p2 = k2.split("|")
            if len(p2) != 6:
                continue
            b2, r2 = _ctx_bench(p2[3])
            if not b2:
                continue
            if (p2[1], p2[2], r2, p2[4]) != ident:
                continue
            subj2 = p2[5] if p2[5] != "unstated" else ""
            if subj and subj2 and subj != subj2:
                continue
            stated.setdefault(k2, []).extend(es2)
        if not stated:
            continue
        attached: List[Dict] = []
        renamed: Dict[str, str] = {}
        for e in list(entity_map[key]):
            # The subject merge's ambiguous-sentence gate does NOT
            # apply here: a benchmark attachment is guarded by
            # subject compatibility, the value tolerance, and the
            # span-slugs guard below — not by the owner. A sentence
            # naming two systems can still state one figure plainly
            # ("GPT-6 Cyber ... developed working exploits for 948 —
            # more than five times the 166 [for GPT-5.6 Sol]"), and
            # withholding the attachment there loses a genuine
            # benchmark match (Nov 7: the 948 LPE figure).
            val = e["claim"].get("numeric_value")
            matches = [k for k, es in stated.items()
                       if any(_bench_merge_close(
                           x["claim"].get("numeric_value", 0), val,
                           x["claim"].get("raw_value", ""),
                           e["claim"].get("raw_value", ""))
                           for x in es)]
            if len(matches) == 1:
                # v1.8.8 r2: value proximity alone must not attach a
                # bench-less score to a benchmark its own sentence
                # never names — "On SWE-bench Verified, ... 76.2"
                # attached to DeepSWE 75.7 by value alone (a false
                # alignment; it had attached to Terminal-Bench the
                # same way). When the sentence names benchmarks and
                # the target is not among them, the entry stands
                # alone. A sentence naming no benchmark attaches as
                # before.
                # (matches[0] is the full entity key — _ctx_bench
                # takes the key's ctx part, parts[3]. Passing the
                # whole key returned "" for the bench, so the guard
                # below blocked EVERY attachment whose sentence named
                # any benchmark — that is how the 0.3pp FLEURS gap
                # was lost: Cohere's bench-less 0.3 names FLEURS in
                # its own sentence and was refused the FLEURS group.)
                target_bench = _ctx_bench(matches[0].split("|")[3])[0]
                span_slugs = _span_bench_slugs(e["claim"].get("span", ""))
                if span_slugs and target_bench not in span_slugs:
                    continue
                target = renamed.get(matches[0], matches[0])
                if target not in entity_map:
                    continue
                target_label = entity_map[target][0]["claim"]["entity_label"]
                target_bench = entity_map[target][0]["claim"].get("benchmark", "")
                # Unify the subject too: the merged identity takes the
                # stated subject from either side (the bench-less side
                # may state it while the benched group does not, and
                # vice versa).
                merged_subject = e["claim"].get("subject", "") or \
                    entity_map[target][0]["claim"].get("subject", "")
                # RC11 (run-28 gap 2): do NOT rename the whole target
                # group to the merged subject. The target group may
                # hold other figures that share the key but not the
                # subject — the 37B model's 38.20, Qwen's 48.30 and
                # the Vals leaderboard's 71.54 all sit under the
                # unstated Terminal-Bench key, and renaming them all
                # to gigachat-3-5 (because one bench-less 30.30
                # matched by value) manufactures a 38.20-vs-30.30
                # conflict. The attaching entry joins the target
                # group under the target's own key instead; the
                # value-set logic still aligns the shared figure.
                # (The old rename's rationale — the later partition
                # splitting on subject — does not apply to generic
                # keys, whose partition is (variant, rel_direction).)
                e["claim"] = {**e["claim"], "entity_key": target,
                              "entity_label": target_label,
                              "subject": merged_subject,
                              "benchmark": target_bench,
                              "benchmark_attached": True}
                entity_map[target].append(e)
                attached.append(e)
        if attached:
            entity_map[key] = [e for e in entity_map[key] if e not in attached]
            if not entity_map[key]:
                del entity_map[key]

    # ── Generic-claim owner-alias merge (subject-attribution build
    # 2026-12-08) ───────────────────────────────────────────────────
    # Two generic groups that differ ONLY in the subject, where the
    # subjects are alias-equivalent (one is a trailing-token suffix
    # of the other — "nano" vs "transcribe-2-nano") and the values
    # agree within tolerance, are the same claim under two namings
    # of one system. The merge takes the longer (more specific)
    # subject, so a source only ever merges INTO a longer-named
    # target. Exactly one alias target per source group, or the
    # source stands alone, never guessed. Owner-unclear entries
    # never merge (they have no owner to alias). A prefix is not a
    # suffix, so "transcribe-2" never merges into "transcribe-2-nano".
    for key in [k for k, es in entity_map.items()
                if es and es[0]["claim"].get("claim_kind") == "generic_quantitative"]:
        if key not in entity_map:
            continue
        parts = key.split("|")
        if len(parts) != 6 or parts[5] == "unstated":
            continue
        src_subject = parts[5]
        src_entries = list(entity_map[key])
        if any(e["claim"].get("owner", "unclear") == "unclear"
               for e in src_entries):
            continue
        targets = []
        for k2, es2 in entity_map.items():
            if k2 == key or not es2:
                continue
            p2 = k2.split("|")
            if len(p2) != 6 or p2[:5] != parts[:5] or p2[5] == "unstated":
                continue
            if not _owner_slug_equivalent(src_subject, p2[5]):
                continue
            if len(p2[5].split("-")) <= len(src_subject.split("-")):
                continue
            if any(_generic_close(x["claim"].get("numeric_value", 0),
                                  y["claim"].get("numeric_value", 0))
                   for x in src_entries for y in es2):
                targets.append(k2)
        if len(targets) != 1:
            continue
        target = targets[0]
        target_label = entity_map[target][0]["claim"]["entity_label"]
        for e in src_entries:
            e["claim"] = {**e["claim"], "entity_key": target,
                          "entity_label": target_label,
                          "owner_merged": True}
            entity_map[target].append(e)
        del entity_map[key]

    # ── Mapped-claim subject merge (v1.8.7, Arch gate point 2) ─────────
    # A benchmark/pricing claim that states no subject attaches to the
    # one stated-subject group with the same (key, variant/era)
    # identity when its value matches that group's values within
    # tolerance — mirroring the generic merge above. Partitioning
    # benchmark groups by subject risks splitting a real alignment
    # when one doc states the subject and another does not (Nov 6
    # SWE-bench Pro 86.3%: no model token before the number in either
    # doc, so both sides are unstated and the merge is a no-op there).
    # Zero or two-plus matching stated groups: the entry stands alone.
    for key, entries in list(entity_map.items()):
        if not entries or entries[0]["claim"].get("claim_kind") == "generic_quantitative":
            continue
        if key not in _BENCHMARK_KEYS and not key.startswith("pricing"):
            continue
        unstated = [e for e in entries if not e["claim"].get("subject")]
        if not unstated:
            continue
        stated_subjects: Dict[str, List[Dict]] = {}
        for e in entries:
            subj = e["claim"].get("subject", "")
            if subj:
                stated_subjects.setdefault(subj, []).append(e)
        if not stated_subjects:
            continue
        for e in list(unstated):
            val = e["claim"].get("numeric_value")
            eff = e["claim"].get("effort", "")
            era = e["claim"].get("era", "")
            # v1.8.8: a stated group matches only when its values are
            # close AND its thinking level is compatible with this
            # entry's — both stated and different means different
            # qualified identities, never an attachment. (Either side
            # unstated is compatible: level-less is provisional, not a
            # different level.)
            # Worker B (v1.8.9 correction): the era must match too —
            # an unstated-era price never stands in for a stated one,
            # and a prior-era price must never attach to a current-
            # era group (or vice versa) on value alone. A prior $10
            # attaches to the prior fable-5-1 group; an unknown-era
            # $8 attaches to the unknown-era fable-5-2 group. (For
            # benchmark keys the era is "" on every side, so the
            # check is a no-op there.)
            matches = [s for s, es in stated_subjects.items()
                       if any(_generic_close(x["claim"].get("numeric_value", 0), val)
                              and (not eff or not x["claim"].get("effort", "")
                                   or x["claim"].get("effort", "") == eff)
                              and x["claim"].get("era", "") == era
                              for x in es)]
            if len(matches) == 1:
                # Worker B (v1.8.9 correction): the same doc restating
                # the same price twice ("The standard price is $8 ...
                # down from $10" after "cutting Fable's API price to
                # $8") is one claim, not two — when the target group
                # already holds this doc's identical value, the
                # unstated restatement is dropped instead of attached
                # as a duplicate entry (live lists one $8 per doc).
                if any(x["doc_idx"] == e["doc_idx"]
                       and _generic_close(x["claim"].get("numeric_value", 0), val)
                       and (not eff or not x["claim"].get("effort", "")
                            or x["claim"].get("effort", "") == eff)
                       for x in stated_subjects[matches[0]]):
                    entity_map[key] = [x for x in entity_map[key] if x is not e]
                    continue
                e["claim"] = {**e["claim"], "subject": matches[0],
                              "subject_attached": True}

    shared_claims: List[Dict] = []
    unique_claims: List[Dict] = []
    conflicts:     List[Dict] = []
    # Subject-attribution build 2026-12-08 (Arch's brief): generic
    # claims whose sentence establishes no owner, split out of
    # multi-doc groups instead of being scored — visible, with value,
    # source, span, and evidence, never an alignment or a conflict.
    owner_unclear: List[Dict] = []
    # v1.8.7 fail-closed gate: claims that minted but could not be
    # typed for comparison (bare pricing) — span + reason each.
    unmatched_claims: List[Dict] = []
    alignment:     List[Dict] = []
    unit_mismatches: List[Dict] = []
    version_mismatches: List[Dict] = []
    evaluation_setting_mismatches: List[Dict] = []
    # Denominator mismatches (v1.8.10a, RC10a item 1): one benchmark
    # reported with different stated denominators — not comparable.
    denominator_mismatches: List[Dict] = []
    presence_absence_mismatches: List[Dict] = []
    variant_mismatches: List[Dict] = []
    # Benchmark mismatches (v1.8.6, P2): one generic identity reported
    # under two different NAMED benchmarks is not comparable at all —
    # neither a conflict nor an alignment.
    benchmark_mismatches: List[Dict] = []
    # Identity splits (v1.8.8, Fix 1): one pricing key that held
    # several qualified identities (era / model / thinking level) —
    # visible NOT_COMPARABLE records, never a silent non-match.
    not_comparable: List[Dict] = []
    # Temporal before→after pairs (v1.8.9 correction, Fix 1): the
    # endpoints of one trajectory, recognised in the group loop below
    # — neither a conflict nor an alignment of equal values.
    temporal_comparisons: List[Dict] = []
    # Conflict integrity (v1.8.8 r3, restored v1.8.9 correction,
    # Fix 3): values that differ beyond tolerance under an INCOMPLETE
    # claim identity — subject, or measurement condition unstated on
    # some side — are neither a conflict nor an alignment. They are
    # listed here, with every value's identity and source span, for a
    # reader to resolve against the sources.
    needs_source_clarification: List[Dict] = []
    # Single-originator generic figures (v1.8.6, P2): orgs whose
    # figures are repeated across sources, for the triage summary.
    vendor_repeat_orgs: set = set()
    # Provisional variant comparisons (v1.8.5): one stated variant
    # compared against unstated sides — counted for the triage summary.
    provisional_variant_comparisons: List[str] = []

    # WTI vs Brent: note their presence but don't call it a conflict
    has_wti   = "wti-crude"   in entity_map
    has_brent = "brent-crude" in entity_map
    crude_note = (
        "WTI and Brent crude benchmarks both present — these are different contracts "
        "(WTI = US delivery; Brent = North Sea/international) and cannot be directly compared."
    ) if (has_wti and has_brent) else ""

    # ── Presence/absence channel (Arch design note 2026-11-01) ──────────
    # Presence and absence are different kinds of evidence, not two values
    # on one axis. Per entity key and document:
    #   PRESENT          — a numeric claim for the entity was extracted
    #   EXPLICITLY_ABSENT — the doc explicitly says the entity is absent
    #                      ("no <entity> row", "<entity> not listed", ...)
    #   NOT_OBSERVED     — the doc merely lacks the entity (never evidence
    #                      of absence, never a conflict)
    #   UNKNOWN          — the doc text was empty / extraction impossible
    # Scope basis, recorded on each mismatch entry: docs in one compare
    # call are the caller-compared set about one topic. Version/page-level
    # scope matching is NOT independently verified by this channel — a
    # caller that needs it must check scope before forwarding a mismatch.
    presence_status: Dict[str, Dict[str, str]] = {}
    for key, entries in entity_map.items():
        label = entries[0]["claim"]["entity_label"]
        present_docs = {e["doc_idx"] for e in entries}
        status: Dict[str, str] = {}
        for doc_idx, doc in enumerate(analyzed_docs):
            name = _doc_name(doc_idx)
            doc_text = doc.get("text", "")
            if doc_idx in present_docs:
                status[name] = "PRESENT"
            elif not doc_text.strip():
                status[name] = "UNKNOWN"
            elif _has_explicit_absence(doc_text, label):
                status[name] = "EXPLICITLY_ABSENT"
            else:
                status[name] = "NOT_OBSERVED"
        presence_status[key] = status

    def _mismatch_entry(key: str, label: str, present_in: List[str]) -> Dict:
        status = presence_status[key]
        absent_in = [n for n, s in status.items() if s == "EXPLICITLY_ABSENT"]
        return {
            "entity_key":   key,
            "entity_label": label,
            "present_in":   present_in,
            "explicitly_absent_in": absent_in,
            "presence_status": status,
            "note": (
                "Presence/absence mismatch: present in one source, explicitly "
                "absent in another. Numeric alignment runs only where both "
                "sides are PRESENT, so the absent side is not numerically "
                "compared. Scope basis: caller-compared set about one topic; "
                "version/page-level scope not independently verified by "
                "this channel."
            ),
        }

    # Variant partitions (v1.8.5, Nov 6): benchmark claims compare
    # within their variant, never across it. Two or more STATED variants
    # for one key → the variants are not comparable at all: record a
    # variant mismatch and compare within each stated partition
    # separately (each partition becomes its own work item below).
    # Zero or one stated variant → compare the whole group as before,
    # with a provisional note when some sides state a variant and
    # others don't. The work list carries the group's variant so the
    # loop body can tag every entry it emits.
    # v1.8.7 (Arch gate point 2): the partition is (variant, subject)
    # for benchmark keys and (era, subject) for pricing keys — two
    # models' scores on one benchmark, two models' per-task costs, and
    # a current price against a prior price are different qualified
    # identities, never a conflict. Everything else partitions by
    # variant alone, as before.
    grouped: List[Tuple[str, List[Dict], str]] = []
    for key, entries in entity_map.items():
        # v1.8.7 (Arch gate point 2): benchmark claims partition by
        # (variant, subject) and pricing claims by (era, subject) —
        # two models' scores, two models' per-task costs, and a
        # current vs a prior price are different qualified identities,
        # never a conflict. The variant splits ONLY when two or more
        # variants are stated: a stated variant against an unstated
        # one is a provisional comparison (v1.8.5), not a split.
        # v1.8.8, Fix 1: pricing partitions also carry effort, so a
        # per-task price at high thinking never compares against the
        # same price at medium — and a price list that spans a
        # sequenced change ("$2 through Nov. 30, then $4 from Dec. 1")
        # partitions into its current and future identities instead of
        # reading as a dispute. Everything else partitions by variant
        # alone, as before.
        stated_variants = {e["claim"].get("variant", "")
                           for e in entries if e["claim"].get("variant")}
        split_variant = len(stated_variants) > 1
        # v1.8.10 (RC10, run-25 gap 4): a "from X to Y" pair is two
        # comparisons, not one — the baseline endpoints (19.2 vs
        # 19.17) and the improved endpoints (30.4 vs 30.42) each
        # align, but lumped as one four-value group their spread
        # reads as a conflict. Split only when BOTH endpoints are
        # stated in the group (a bare score with no "to" stays in the
        # unmarked partition — it is neither endpoint, so guessing
        # which one it is would be a fabrication).
        stated_endpoints = {e["claim"].get("endpoint", "")
                            for e in entries if e["claim"].get("endpoint")}
        split_endpoint = {"before", "after"} <= stated_endpoints
        def _part_key(e):
            c = e["claim"]
            if key in _BENCHMARK_KEYS:
                v = c.get("variant", "") if split_variant else ""
                ep = c.get("endpoint", "") if split_endpoint else ""
                # RC11 (run-28 gap 2): the mode partitions a benchmark
                # unconditionally — Reasoning and Instant are different
                # measurements (like pricing effort), so an Instant
                # figure never shares a partition with a Reasoning one.
                return (v, c.get("subject", ""), ep, c.get("mode", ""))
            if key == "context-window":
                # RC11 (run-30 gap A1): two models' windows are
                # different figures — GigaChat 3.5's 262,144 must never
                # pool with GigaChat 4's 1,048,576 — so the subject
                # partitions the key, as for benchmarks.
                return (c.get("variant", ""), c.get("subject", ""), "", c.get("mode", ""))
            if key.startswith("pricing"):
                return (c.get("era", ""), c.get("subject", ""), c.get("effort", ""))
            if key.startswith("generic|"):
                # v1.8.9 (run-20 gap 12): a relative-delta group whose
                # sides point opposite directions ("25% cheaper" vs
                # "50% more") is two identities, not a dispute — the
                # direction lives on the claim, not in the key (the
                # pinned "rel" key is unchanged), so the partition
                # splits mixed-direction groups here. Same-direction
                # groups stay one partition and compare as before.
                return (c.get("variant", ""), c.get("rel_direction", ""), "")
            return (c.get("variant", ""), "", "")
        partitions: Dict[Tuple[str, ...], List[Dict]] = {}
        for e in entries:
            partitions.setdefault(_part_key(e), []).append(e)
        if split_variant:
            variant_mismatches.append({
                "entity_key":   key,
                "entity_label": entries[0]["claim"]["entity_label"],
                "variants":     sorted(stated_variants),
                "values":       [
                    {"source": _doc_name(e["doc_idx"]), "value": e["claim"]["numeric_value"],
                     "unit": e["claim"]["unit"], "raw": e["claim"]["raw_value"],
                     "version": e["claim"].get("version", ""),
                     "shot_count": e["claim"].get("shot_count"),
                     "variant": e["claim"].get("variant", "")}
                    for e in entries
                ],
                "note": (
                    "Same benchmark reported in different variants across sources "
                    "(e.g. Pro vs Verified) — scores from different variants are not "
                    "directly comparable. Each variant was compared within itself; "
                    "do not read as a conflict or an alignment."
                ),
            })
        group_variant = next(iter(stated_variants), "") if not split_variant else ""
        if len(partitions) > 1:
            if key.startswith("pricing"):
                # v1.8.8, Fix 1: the identity split is a visible
                # NOT_COMPARABLE record, not a silent non-match — the
                # key held several qualified identities (era / model /
                # thinking level), and no two of them may conflict.
                # (Generic keys split differently: a relative delta and
                # an absolute rate, or a plan price and a per-unit
                # price, mint under different keys by construction, so
                # their non-comparability is structural, not recorded
                # here. Benchmark variant splits already have
                # variant_mismatches above.)
                # Gaps build 2026-12-10 (run-40 gap 2): a pricing
                # tension note. The per-image rate is unchanged
                # ($0.034 = $0.034) while the per-request totals
                # scale with layer count (a four-layer 2K example
                # $0.2016 vs $0.0504 flat) — "same price" and "4x
                # the bill" are both true, at different units. When
                # two values in one key stand in an exact integer
                # ratio >= 2 and one side's context mentions a layer
                # while the other's mentions a flat image, the note
                # says so, so the not_comparable record does not hide
                # the tension behind the split. The check is pairwise
                # (a layered total against its flat counterpart),
                # not max-over-min across the whole key — the key
                # also holds per-million rates ($30, $15) whose ratio
                # to a per-image price is meaningless.
                _tension_note = ""
                _flat_vals = []
                for part in partitions.values():
                    for e in part:
                        _v = e["claim"]["numeric_value"]
                        _ctx = e["claim"].get("context", "") or ""
                        _flat_vals.append((_v, _ctx))
                _tension_ratio = None
                for _i, (_va, _ca) in enumerate(_flat_vals):
                    for _vb, _cb in _flat_vals[_i + 1:]:
                        if min(_va, _vb) <= 0:
                            continue
                        _r = max(_va, _vb) / min(_va, _vb)
                        if abs(_r - round(_r)) < 1e-9 and round(_r) >= 2 \
                                and re.search(r"\blayer\b", _ca + " " + _cb, re.I) \
                                and re.search(r"\bflat\b", _ca + " " + _cb, re.I):
                            _tension_ratio = round(_r)
                            break
                    if _tension_ratio is not None:
                        break
                if _tension_ratio is not None:
                    _tension_note = (
                        f" Pricing tension: the per-request totals "
                        f"in this key scale about {_tension_ratio}x "
                        f"over the per-image rate (layered vs flat "
                        f"billing) — the unit price is unchanged "
                        f"while the bill multiplies with layer count. "
                        f"Same price and a bigger bill are both true, "
                        f"at different units."
                    )
                not_comparable.append({
                    "entity_key":   key,
                    "entity_label": entries[0]["claim"]["entity_label"],
                    "identities": [
                        {"era": pk[0], "subject": pk[1], "effort": pk[2],
                         "values": [{"source": _doc_name(e["doc_idx"]),
                                     "value": e["claim"]["numeric_value"],
                                     "unit": e["claim"]["unit"],
                                     "raw": e["claim"]["raw_value"],
                                     "context": e["claim"].get("context", "")}
                                    for e in part]}
                        for pk, part in partitions.items()
                    ],
                    "note": (
                        "Same pricing key reported under different "
                        "identities (era / model / thinking level) — "
                        "including an unstated era, which never stands "
                        "in for a stated one. Figures from different "
                        "identities are not directly comparable. Do not "
                        "read as a conflict or an alignment. Each value "
                        "carries its source span (context) so the "
                        "figure can be checked where it was written."
                        + _tension_note
                    ),
                })
            for pk, part in partitions.items():
                grouped.append((key, part, pk[0] if split_variant else group_variant))
        else:
            grouped.append((key, entries, group_variant))

    # A presence/absence mismatch is recorded once per key, even when
    # the key was split into several variant partitions.
    _presence_mismatch_done: set = set()

    # ── Cross-unit / separability / revision outputs (v1.8.9) ─────────
    # Collected during the group loop and reported after it: multiplier
    # claims (never compared as facts), revision groups (never counted
    # as agreement), and the separability report (built from the raw
    # claims, not the groups).
    multiplier_entries: List[Dict] = []
    revision_notes: List[Dict] = []
    headline_entries: List[Dict] = []

    def _identity_gaps(key: str, group: List[Dict], generic: bool) -> List[str]:
        # v1.8.8 r3, restored v1.8.9 correction (Fix 3), with TWO
        # documented deviations. (1) The r3 "era" gap is NOT applied.
        # Era is partition-scoped in this tree — a group never mixes
        # eras, so the era gap could only fire when era is unstated
        # on EVERY side, and this work copy pins that case to compare
        # ("still compares two undated prices", v1.8.8 repair):
        # two undated prices that disagree conflict; mixed-era groups
        # never reach this gate because they split into
        # not_comparable records instead. (2) The r3 "subject" gap is
        # not applied to mapped claims when subject is unstated on
        # EVERY side (see the subject branch below): this tree's
        # mapped extraction leaves subject empty even when the
        # sentence names the model, so all-empty is an extraction gap
        # there, not an incomplete identity. Everything else is r3
        # verbatim: subject (mixed/differs, and all-unstated generic),
        # variant, version, shot count, generic benchmark/time, and
        # one source reporting several values.
        is_bench = key in _BENCHMARK_KEYS
        is_price = key.startswith("pricing")
        if not (is_bench or is_price or generic):
            return []
        gaps: List[str] = []

        def _partial(field: str) -> bool:
            stated = [bool(e["claim"].get(field)) for e in group]
            return any(stated) and not all(stated)

        subjects = [e["claim"].get("subject", "") for e in group]
        if any(subjects) and not all(subjects):
            gaps.append("subject")
        elif len(set(subjects)) > 1:
            gaps.append("subject (differs)")
        elif generic and not any(subjects):
            # Generic extraction reliably names the subject when the
            # sentence states one, so an all-unstated generic identity
            # is genuinely incomplete. Mapped claims are different:
            # this tree's mapped extraction often leaves subject empty
            # even when the sentence names the model ("On GPQA, Opus
            # 5.5 scored 87.0%"), so all-empty there is an extraction
            # gap, not evidence of an incomplete identity — and a
            # genuine same-model benchmark dispute must still
            # conflict. (v1.8.8 r3's verbatim rule would suppress it.)
            gaps.append("subject")
        if is_price:
            if key == "pricing-per-task" and not all(e["claim"].get("effort") for e in group):
                gaps.append("condition (thinking level)")
        if is_bench:
            if _partial("variant"):
                gaps.append("variant")
            if _partial("version"):
                gaps.append("version")
            shots = [e["claim"].get("shot_count") is not None for e in group]
            if any(shots) and not all(shots):
                gaps.append("shot count")
        if is_bench or is_price:
            # One source reporting two different values under one
            # identity is an extraction ambiguity inside that source,
            # not evidence that two sources disagree. (Generic groups
            # resolve this earlier by comparing value sets.)
            per_doc: Dict[int, set] = {}
            for e in group:
                per_doc.setdefault(e["doc_idx"], set()).add(e["claim"]["numeric_value"])
            if any(len(v) > 1 for v in per_doc.values()):
                gaps.append("one source reports several values")
        if generic:
            if _partial("benchmark"):
                gaps.append("benchmark")
            if _partial("time"):
                gaps.append("time")
            elif len({e["claim"].get("time", "") for e in group}) > 1:
                gaps.append("time (differs)")
        return gaps

    def _identity_values(group: List[Dict]) -> List[Dict]:
        out = []
        for e in group:
            c = e["claim"]
            vo = {"source": _doc_name(e["doc_idx"]), "value": c["numeric_value"],
                  "unit": c["unit"], "raw": c["raw_value"],
                  "subject": c.get("subject", ""),
                  "context": c.get("span") or c.get("context", "")}
            for f in ("era", "effort", "variant", "version", "qualifier", "time", "benchmark",
                      "denominator", "endpoint"):
                if c.get(f):
                    vo[f] = c[f]
            if c.get("shot_count") is not None:
                vo["shot_count"] = c["shot_count"]
            if c.get("subject_attached"):
                vo["subject_attached"] = True
            out.append(vo)
        return out

    for key, entries, variant in grouped:
        # v1.8.9 (run-20 gap 11): a multiplier claim is a headline
        # exaggeration metric, not a fact — it never aligns, conflicts,
        # or counts as a unique. It is routed to the speed-ratio check
        # (measured durations vs claimed multiplier) below.
        if key.startswith("generic|multiplier|"):
            multiplier_entries.extend(entries)
            # A headline multiplier is ALSO a headline figure — it
            # belongs in headline_weighting as the bias signal that
            # the publisher led with it (the speed-ratio check below
            # dedupes it against the body multiplier).
            for e in entries:
                if e["claim"].get("from_headline"):
                    headline_entries.append(e)
            continue
        # v1.8.9 (run-20 follow-on 1): headline score claims are bias
        # signal, never facts — routed out of the group loop into
        # headline_weighting, like multipliers.
        if key.startswith("generic|headline|"):
            headline_entries.extend(entries)
            continue
        # ── Generic-claim group shaping (v1.8.6, P2) ─────────────────────
        is_generic = bool(entries) and entries[0]["claim"].get("claim_kind") == "generic_quantitative"
        if is_generic:
            # Subject-attribution build 2026-12-08 (Arch's brief):
            # owner-unclear entries never score. In a multi-doc
            # group, split them out into the owner_unclear bucket
            # (visible, with value, source, span, and evidence) and
            # let only the owner-bound entries compare. A group left
            # with no bound entries is entirely owner-unclear.
            # Single-doc groups keep the existing unique handling —
            # the figure was never going to be compared.
            _doc_ids_all = {e["doc_idx"] for e in entries}
            if len(_doc_ids_all) > 1:
                # A threshold-vs-point group (an "up to" ceiling
                # against a plain point value) needs BOTH entries in
                # the group: the downstream threshold logic routes
                # the pair to clarification (compatible) instead of
                # aligning or conflicting it. Withholding the
                # owner-unclear point value would hide the pair
                # entirely, so the partition does not apply here.
                _has_threshold = any(
                    e["claim"].get("qualifier", "") in _CEILING_QUALS | _FLOOR_QUALS
                    for e in entries)
                # Delta families (relative improvement,
                # percentage-point gap) have no single owner by
                # nature — an unclear owner there is normal, never a
                # reason to withhold the figure (see
                # _owner_partition_applies, which also covers
                # rel-flagged deltas and count-noun families whose
                # "unstated" is a complete identity). And a claim the
                # merges ATTACHED (subject_attached /
                # benchmark_attached / owner_merged) has an owner
                # established by the merge's unique-value discipline
                # plus the ambiguous-sentence gate — it scores under
                # that owner (the 48.5% "new model" figure, the 60%
                # fewer-blocks figure). Only an unattached
                # owner-unclear entry the partition covers is
                # withheld here.
                # The partition applies only to a MIXED group (bound
                # entries plus unclear ones): an unclear entry must
                # not pollute a bound comparison. An entirely
                # owner-unclear group has no bound comparison to
                # pollute — it goes through the verdict loop, which
                # aligns it under "unstated" when the values agree
                # and routes it to clarification (denominator,
                # threshold, subject) when they do not; the disown
                # gate then drops a clarified shared entry into
                # shared_claims_excluded. That is the pinned
                # behaviour for the bare table-row score and the
                # KingBench 33.2/60-vs-100 denominator case.
                _bound = [e for e in entries
                          if e["claim"].get("owner", "unclear") != "unclear"]
                _unclear = [] if (_has_threshold or not _bound) else [e for e in entries
                            if e["claim"].get("owner", "unclear") == "unclear"
                            and _owner_partition_applies(e["claim"])
                            and not e["claim"].get("subject_attached")
                            and not e["claim"].get("benchmark_attached")
                            and not e["claim"].get("owner_merged")]
                if _unclear:
                    for e in _unclear:
                        owner_unclear.append({
                            "entity_key": key,
                            "entity_label": entries[0]["claim"]["entity_label"],
                            "value": e["claim"]["numeric_value"],
                            "unit": e["claim"]["unit"],
                            "raw": e["claim"]["raw_value"],
                            "source": _doc_name(e["doc_idx"]),
                            "span": e["claim"].get("span", ""),
                            "metric": e["claim"].get("metric", ""),
                            "benchmark": e["claim"].get("benchmark", ""),
                            "owner_evidence": e["claim"].get("owner_evidence", ""),
                            "note": ("Owner unclear: the sentence does not "
                                     "establish which system this number was "
                                     "measured on, so it takes no part in "
                                     "agreement or conflict scoring."),
                        })
                    entries = [e for e in entries
                               if e["claim"].get("owner", "unclear") != "unclear"]
                    if not entries:
                        continue
            # (a) Revision guard (v1.8.9, run-20 gap 10 residual): a
            # group holding a revision-marked claim whose values
            # differ is a REVISION, not an agreement — "revised:
            # 1336 → 1333", not "aligned [1336, 1336, 1333]". This is
            # exactly the catch that matters: a revision that reads
            # as agreement is how a pattern of failure gets re-minted
            # as a pattern of success or consistency. The group is
            # surfaced as a revision (shared entry annotated, values
            # stacked with their sources) and never enters alignment.
            if any(e["claim"].get("revision") for e in entries):
                _rev_vals = {e["claim"]["numeric_value"] for e in entries}
                if len(_rev_vals) > 1:
                    _rev_vobjs = []
                    for e in entries:
                        _vo = {"source": _doc_name(e["doc_idx"]),
                               "value": e["claim"]["numeric_value"],
                               "unit": e["claim"]["unit"],
                               "raw": e["claim"]["raw_value"],
                               "version": e["claim"].get("version", ""),
                               "shot_count": e["claim"].get("shot_count"),
                               "variant": e["claim"].get("variant", ""),
                               "span": e["claim"].get("span", ""),
                               "metric": e["claim"].get("metric", ""),
                               "benchmark": e["claim"].get("benchmark", ""),
                               "context": e["claim"].get("context", ""),
                               "qualifier": e["claim"].get("qualifier", ""),
                               "time": e["claim"].get("time", ""),
                               "attribution": e["claim"].get("attribution", ""),
                               "revision": bool(e["claim"].get("revision")),
                               "revision_cue": e["claim"].get("revision_cue", ""),
                               "revision_date": e["claim"].get("revision_date", "")}
                        if e["claim"].get("rank") is not None:
                            _vo["rank"] = e["claim"]["rank"]
                        _rev_vobjs.append(_vo)
                    _prev = [v for v, e in zip(_rev_vobjs, entries)
                             if not e["claim"].get("revision")]
                    _new = [v for v, e in zip(_rev_vobjs, entries)
                            if e["claim"].get("revision")]
                    _prev_vals = sorted({v["value"] for v in _prev})
                    _new_vals = sorted({v["value"] for v in _new})
                    _rev_label = entries[0]["claim"]["entity_label"]
                    _rev_note = (
                        f"Revised: {', '.join(str(v) for v in _prev_vals)} → "
                        f"{', '.join(str(v) for v in _new_vals)}"
                        + (f" ({_new[0].get('revision_date')})"
                           if _new and _new[0].get("revision_date") else "")
                        + " — the board moved; do not read as agreement. "
                        "A revision that reads as agreement is how a "
                        "pattern of failure gets re-minted as success."
                    )
                    revision_notes.append({
                        "entity_key": key,
                        "entity_label": _rev_label,
                        "previous": _prev,
                        "revised": _new,
                        "note": _rev_note,
                    })
                    shared_claims.append({
                        "entity_key": key,
                        "entity_label": _rev_label,
                        "found_in_docs": list(dict.fromkeys(
                            _doc_name(e["doc_idx"]) for e in entries)),
                        "values": _rev_vobjs,
                        "variant": variant,
                        "claim_kind": "generic_quantitative",
                        "revision": True,
                        "revision_note": _rev_note,
                    })
                    continue
            # (b) Benchmark guard: two different NAMED benchmarks in
            # one group is a benchmark mismatch, not a comparison.
            # Compared case-insensitively: "FrontierCode" and
            # "frontiercode" are the same benchmark (the table-row pass
            # records the display name, the benchmark merge the slug).
            named_benches = {e["claim"].get("benchmark", "").lower()
                             for e in entries} - {""}
            if len(named_benches) > 1:
                benchmark_mismatches.append({
                    "entity_key":   key,
                    "entity_label": entries[0]["claim"]["entity_label"],
                    "benchmarks":   sorted({e["claim"].get("benchmark", "")
                                            for e in entries} - {""}),
                    "values":       [
                        {"source": _doc_name(e["doc_idx"]), "value": e["claim"]["numeric_value"],
                         "unit": e["claim"]["unit"], "raw": e["claim"]["raw_value"],
                         "benchmark": e["claim"].get("benchmark", "")}
                        for e in entries
                    ],
                    "note": (
                        "Same generic identity reported under different named benchmarks "
                        "across sources — figures from different benchmarks are not directly "
                        "comparable. Do not read as a conflict or an alignment."
                    ),
                })
                continue
            # (c) A group compares ACROSS documents, never within one:
            # a single-doc group emits one unique claim per distinct
            # value (a doc that states 61 patched and 43 in staging is
            # not disagreeing with itself).
            doc_ids = {e["doc_idx"] for e in entries}
            if len(doc_ids) == 1:
                if any(s == "EXPLICITLY_ABSENT" for s in presence_status[key].values()):
                    if key not in _presence_mismatch_done:
                        presence_absence_mismatches.append(
                            _mismatch_entry(key, entries[0]["claim"]["entity_label"],
                                            [_doc_name(e["doc_idx"]) for e in entries])
                        )
                        _presence_mismatch_done.add(key)
                    continue
                seen_vals: Dict[float, Dict] = {}
                for e in entries:
                    seen_vals.setdefault(e["claim"]["numeric_value"], e)
                for v, e in seen_vals.items():
                    unique_claims.append(_generic_unique_entry(
                        key, entries[0]["claim"]["entity_label"],
                        _doc_name(e["doc_idx"]), e["claim"], variant))
                continue
            # (c) Multi-doc groups compare VALUE SETS, not modals: one
            # identity can hold two distinct claims in the same document
            # (1,724 reproduced vulnerabilities AND 81 novel Firefox
            # vulnerabilities; 948 post-dedup AND 1,169 pre-dedup
            # exploits). Each value reported by 2+ docs is its own
            # aligned group; a value in one doc only splits out as a
            # unique. A doc's modal, when a single shared value is
            # compared, is the most frequent value ANOTHER doc also
            # reports (not merely its own most frequent value).
            by_value: Dict[float, List[Dict]] = {}
            for e in entries:
                by_value.setdefault(e["claim"]["numeric_value"], []).append(e)
            shared_vals = [v for v, es in by_value.items()
                           if len({e["doc_idx"] for e in es}) >= 2]
            if len(shared_vals) >= 2:
                for v in sorted(shared_vals):
                    ves = by_value[v]
                    vobjs = []
                    for e in ves:
                        vo = {"source": _doc_name(e["doc_idx"]),
                              "value": e["claim"]["numeric_value"],
                              "unit": e["claim"]["unit"],
                              "raw": e["claim"]["raw_value"],
                              "version": e["claim"].get("version", ""),
                              "shot_count": e["claim"].get("shot_count"),
                              "variant": e["claim"].get("variant", ""),
                              "span": e["claim"].get("span", ""),
                              "metric": e["claim"].get("metric", ""),
                              "benchmark": e["claim"].get("benchmark", ""),
                              "context": e["claim"].get("context", ""),
                              "qualifier": e["claim"].get("qualifier", ""),
                              "time": e["claim"].get("time", ""),
                              "attribution": e["claim"].get("attribution", "")}
                        vobjs.append(vo)
                    shared_claims.append({
                        "entity_key": key,
                        "entity_label": entries[0]["claim"]["entity_label"],
                        "found_in_docs": list(dict.fromkeys(
                            _doc_name(e["doc_idx"]) for e in ves)),
                        "values": vobjs,
                        "variant": variant,
                        "claim_kind": "generic_quantitative",
                    })
                    attr_orgs = sorted(
                        {e["claim"].get("attribution", "") for e in ves} - {""})
                    align_entry: Dict = {
                        "entity_key": key,
                        "entity_label": entries[0]["claim"]["entity_label"],
                        "spread": 0.0,
                        "values": vobjs,
                        "variant": variant,
                        "claim_kind": "generic_quantitative",
                        "attribution": attr_orgs,
                    }
                    if len(attr_orgs) == 1:
                        align_entry["attribution_note"] = (
                            f"All compared sources that name an attributor attribute this figure to "
                            f"{attr_orgs[0]} — the figure is repeated across sources, not "
                            "independently verified.")
                        vendor_repeat_orgs.add(attr_orgs[0])
                    alignment.append(align_entry)
                for v, es in by_value.items():
                    if v not in shared_vals:
                        for e in es:
                            unique_claims.append(_generic_unique_entry(
                                key, entries[0]["claim"]["entity_label"],
                                _doc_name(e["doc_idx"]), e["claim"], variant))
                continue
            by_doc: Dict[int, List[Dict]] = {}
            for e in entries:
                by_doc.setdefault(e["doc_idx"], []).append(e)
            cmp_entries: List[Dict] = []
            for doc_idx, doc_entries in by_doc.items():
                vals = [e["claim"]["numeric_value"] for e in doc_entries]
                if len(set(vals)) == 1:
                    cmp_entries.extend(doc_entries)
                    continue
                counts: Dict[float, int] = {}
                for v in vals:
                    counts[v] = counts.get(v, 0) + 1
                other_vals = {e["claim"]["numeric_value"] for e in entries
                              if e["doc_idx"] != doc_idx}
                ranked = sorted(counts, key=lambda v: -counts[v])
                modal = next((v for v in ranked if v in other_vals), ranked[0])
                cmp_entries.extend(
                    [e for e in doc_entries if e["claim"]["numeric_value"] == modal])
                for e in doc_entries:
                    if e["claim"]["numeric_value"] != modal:
                        unique_claims.append(_generic_unique_entry(
                            key, entries[0]["claim"]["entity_label"],
                            _doc_name(doc_idx), e["claim"], variant,
                            note=(
                                f"Also reported in {_doc_name(doc_idx)} alongside the compared "
                                f"value {modal}: a different count for this identity in the same "
                                "document, not compared."
                            )))
            entries = cmp_entries

        # ── Mapped-claim shaping (v1.8.7, Arch gate point 3) ─────────
        # A group compares ACROSS documents, never within one: one
        # document can never self-conflict. All entries from one doc →
        # one unique per distinct value (a benchmark table row is a
        # value set with different qualified identities, not a dispute).
        # A bare "pricing" claim (no resolvable tier) is fail-closed:
        # it is never compared — it lands as a unique with a note.
        if not is_generic:
            doc_ids = {e["doc_idx"] for e in entries}
            if len(doc_ids) == 1:
                # A lone mapped claim where another doc EXPLICITLY
                # lacks the entity is a presence/absence mismatch,
                # not a merely unique claim.
                if any(s == "EXPLICITLY_ABSENT" for s in presence_status[key].values()):
                    if key not in _presence_mismatch_done:
                        presence_absence_mismatches.append(
                            _mismatch_entry(key, entries[0]["claim"]["entity_label"],
                                            [_doc_name(e["doc_idx"]) for e in entries])
                        )
                        _presence_mismatch_done.add(key)
                    continue
                seen_vals: Dict[float, Dict] = {}
                for e in entries:
                    seen_vals.setdefault(e["claim"]["numeric_value"], e)
                for v, e in seen_vals.items():
                    unique_claims.append({
                        "entity_key":   key,
                        "entity_label": entries[0]["claim"]["entity_label"],
                        "found_in":     _doc_name(e["doc_idx"]),
                        "value":        v,
                        "unit":         e["claim"]["unit"],
                        "raw":          e["claim"]["raw_value"],
                        "variant":      variant,
                    })
                continue
            if key == "pricing":
                for e in entries:
                    unique_claims.append({
                        "entity_key":   key,
                        "entity_label": entries[0]["claim"]["entity_label"],
                        "found_in":     _doc_name(e["doc_idx"]),
                        "value":        e["claim"]["numeric_value"],
                        "unit":         e["claim"]["unit"],
                        "raw":          e["claim"]["raw_value"],
                        "variant":      variant,
                        "note": (
                            "Unresolved pricing tier (no input/output/cached/"
                            "per-task/fast/batch word could be assigned) — "
                            "fail-closed: never compared, listed for the "
                            "reader to resolve."
                        ),
                    })
                    # v1.8.7 fail-closed gate: the abstention is visible
                    # as its own list (span + reason), not only buried
                    # in unique_claims.
                    unmatched_claims.append({
                        "entity_key": key,
                        "source":     _doc_name(e["doc_idx"]),
                        "value":      e["claim"]["numeric_value"],
                        "span":       e["claim"].get("span", "")[:200],
                        "reason":     "unresolved pricing tier — no input/output/cached/per-task/fast/batch word assigned",
                    })
                continue

        label      = entries[0]["claim"]["entity_label"]
        doc_names  = [_doc_name(e["doc_idx"]) for e in entries]
        values     = [e["claim"]["numeric_value"] for e in entries]
        units      = [e["claim"]["unit"]          for e in entries]
        raws       = [e["claim"]["raw_value"]      for e in entries]

        val_objs = []
        for e in entries:
            vo = {"source": _doc_name(e["doc_idx"]), "value": e["claim"]["numeric_value"],
                  "unit": e["claim"]["unit"], "raw": e["claim"]["raw_value"],
                  "version": e["claim"].get("version", ""),
                  "shot_count": e["claim"].get("shot_count"),
                  "variant": e["claim"].get("variant", "")}
            # v1.8.10a (RC10a item 1): an aligned value carries its
            # denominator and endpoint, so a reader can see what the
            # values were compared AS — "33.2/60" and "33.2/100" must
            # never print as the same bare 33.2.
            if e["claim"].get("denominator"):
                vo["denominator"] = e["claim"]["denominator"]
            if e["claim"].get("endpoint"):
                vo["endpoint"] = e["claim"]["endpoint"]
            if e["claim"].get("claim_kind") == "generic_quantitative":
                vo.update({
                    "span": e["claim"].get("span", ""),
                    "metric": e["claim"].get("metric", ""),
                    "benchmark": e["claim"].get("benchmark", ""),
                    "context": e["claim"].get("context", ""),
                    "qualifier": e["claim"].get("qualifier", ""),
                    "time": e["claim"].get("time", ""),
                    "attribution": e["claim"].get("attribution", ""),
                })
                if e["claim"].get("effort"):
                    vo["effort"] = e["claim"]["effort"]
                if e["claim"].get("rank") is not None:
                    vo["rank"] = e["claim"]["rank"]
                if e["claim"].get("revision"):
                    vo["revision"] = True
                    vo["revision_cue"] = e["claim"].get("revision_cue", "")
                    vo["revision_date"] = e["claim"].get("revision_date", "")
            val_objs.append(vo)

        if len(entries) == 1:
            # A lone claim where another doc EXPLICITLY lacks the entity
            # is a presence/absence mismatch, not a merely unique claim.
            if any(s == "EXPLICITLY_ABSENT" for s in presence_status[key].values()):
                if key not in _presence_mismatch_done:
                    presence_absence_mismatches.append(
                        _mismatch_entry(key, label, doc_names)
                    )
                    _presence_mismatch_done.add(key)
                continue
            if is_generic:
                unique_claims.append(_generic_unique_entry(
                    key, label, doc_names[0], entries[0]["claim"], variant))
                continue
            unique_claims.append({
                "entity_key":   key,
                "entity_label": label,
                "found_in":     doc_names[0],
                "value":        values[0],
                "unit":         units[0],
                "raw":          raws[0],
                "variant":      variant,
            })
            continue

        shared_entry = {
            "entity_key":    key,
            "entity_label":  label,
            "found_in_docs": list(dict.fromkeys(doc_names)),
            "values":        val_objs,
            "variant":       variant,
        }
        if is_generic:
            shared_entry["claim_kind"] = "generic_quantitative"
        shared_claims.append(shared_entry)

        # Shared key, but some compared doc explicitly lacks the entity:
        # record the mismatch alongside (not instead of) numeric comparison
        # of the PRESENT sides.
        if any(s == "EXPLICITLY_ABSENT" for s in presence_status[key].values()):
            if key not in _presence_mismatch_done:
                presence_absence_mismatches.append(
                    _mismatch_entry(key, label, doc_names)
                )
                _presence_mismatch_done.add(key)

        # Skip crude benchmark conflict check — already noted as different contracts
        if key in _CRUDE_KEYS and crude_note:
            continue

        # Unit guard (Sieve gap 2026-10-31: a count vs a percentage on the
        # same entity was read as one comparable series). Different
        # non-empty units are not comparable at all — neither a conflict
        # nor an alignment. An empty unit is "unspecified", not a unit,
        # so "$2,650" vs "2650" still compares; but a bare number
        # followed by a count word ("94 problems") carries unit "count"
        # (see the colon pass), so counts never merge with percentages.
        specified_units = {u for u in units if u}
        if len(specified_units) > 1:
            unit_mismatches.append({
                "entity_key":   key,
                "entity_label": label,
                "units":        sorted(specified_units),
                "values":       val_objs,
                "variant":      variant,
                "note": (
                    "Same entity reported in different units across sources "
                    "(e.g. a count vs a percentage) — values are not directly "
                    "comparable. Do not read as a conflict or an alignment."
                ),
            })
            continue

        # Version gate (Arch review 2026-11-04): the same benchmark in
        # different declared versions is not comparable — neither a
        # conflict nor an alignment. Only positive version disagreement
        # fires: unversioned claims still compare (see _BENCHMARK_KEYS).
        named_versions = {e["claim"].get("version", "") for e in entries} - {""}
        if key in _BENCHMARK_KEYS and len(named_versions) > 1:
            version_mismatches.append({
                "entity_key":   key,
                "entity_label": label,
                "versions":     sorted(named_versions),
                "values":       val_objs,
                "variant":      variant,
                "note": (
                    "Same benchmark reported in different versions across "
                    "sources — scores from different versions are not directly "
                    "comparable. Do not read as a conflict or an alignment."
                ),
            })
            continue

        # Denominator gate (v1.8.10a, RC10a item 1): the same benchmark
        # reported with different STATED denominators is not comparable
        # — 33.2/60 and 33.2/100 are different figures, not two readings
        # of one. Only positive denominator disagreement fires: an
        # unstated denominator still compares (provisionally), as with
        # the version gate above. The denominator is part of the figure's
        # identity (see the single-source figure key), so a group that
        # mixes denominators never aligns or conflicts.
        named_denominators = {e["claim"].get("denominator", "") for e in entries} - {""}
        if key in _BENCHMARK_KEYS and len(named_denominators) > 1:
            denominator_mismatches.append({
                "entity_key":   key,
                "entity_label": label,
                "denominators": sorted(named_denominators),
                "values":       val_objs,
                "variant":      variant,
                "note": (
                    "Same benchmark reported with different denominators across "
                    "sources (e.g. 33.2 out of 60 vs 33.2 out of 100) — scores "
                    "on different scales are not directly comparable. Do not "
                    "read as a conflict or an alignment."
                ),
            })
            continue

        # Shot-count gate (Arch review 2026-11-05, v1.8.1): a shot count
        # is a measurement-condition attribute, not a performance result.
        # Different STATED shot counts block direct score comparison —
        # the scores were measured under different evaluation settings —
        # and land in evaluation_setting_mismatches with a note naming
        # the difference. When no side states a shot count (or only one
        # side does), the comparison proceeds PROVISIONALLY, but the
        # missing conditions stay visible on the entry: a score must
        # never be called aligned or conflicting while its measurement
        # conditions are unstated and invisible.
        named_shots: set = set()
        evaluation_note = ""
        if key in _BENCHMARK_KEYS:
            shots = [e["claim"].get("shot_count") for e in entries]
            named_shots = {s for s in shots if s is not None}
            if len(named_shots) > 1:
                evaluation_setting_mismatches.append({
                    "entity_key":   key,
                    "entity_label": label,
                    "shot_counts":  sorted(named_shots),
                    "values":       val_objs,
                    "variant":      variant,
                    "note": (
                        "Same benchmark evaluated under different shot counts "
                        f"({', '.join(str(s) + '-shot' for s in sorted(named_shots))}) — "
                        "scores measured under different evaluation settings are not "
                        "directly comparable. Do not read as a conflict or an alignment."
                    ),
                })
                continue
            if named_shots:
                stated = next(iter(named_shots))
                if any(s is None for s in shots):
                    evaluation_note = (
                        f"Shot count stated in some sources ({stated}-shot) and unstated "
                        "elsewhere — comparison is provisional; missing evaluation "
                        "conditions must remain visible."
                    )
                else:
                    evaluation_note = f"All sources state {stated}-shot evaluation."
            else:
                evaluation_note = (
                    "Shot count not stated in any source — comparison is provisional; "
                    "missing evaluation conditions must remain visible."
                )

        vals_sorted = sorted(values)
        spread      = vals_sorted[-1] - vals_sorted[0]

        # Variant conditions (v1.8.5): when one stated variant is
        # compared against unstated sides, the comparison is
        # provisional — the unstated side may be a different variant.
        # (Within a stated partition every side states the same variant,
        # so this only fires for the whole-group provisional case.)
        variant_conditions = ""
        if key in _BENCHMARK_KEYS:
            named_variants = {e["claim"].get("variant", "") for e in entries} - {""}
            if len(named_variants) == 1 and any(e["claim"].get("variant", "") == "" for e in entries):
                variant_conditions = (
                    f"Variant stated in some sources ({next(iter(named_variants))}) and unstated "
                    "elsewhere — comparison is provisional; the unstated side may be a different variant."
                )

        # Tolerance: for rate/yield/% values (<20) use 0.15 pp;
        # for price levels (>=20) use 2% relative.
        if all(abs(v) < 20 for v in values):
            is_conflict = spread > 0.15
        else:
            reference   = abs(vals_sorted[0]) if vals_sorted[0] != 0 else 1.0
            is_conflict = spread > reference * 0.02

        if key.startswith("share-close|"):
            is_conflict = spread != 0
            for value, entry in zip(val_objs, entries):
                value["source_span"] = entry["claim"]["context"]

        # Qualifier rules (v1.8.6, P2): an "up to"/"at most" ceiling
        # makes lower values compatible, not a conflict; an approximate
        # qualifier ("about", "~") widens the tolerance for that pair.
        qualifier_note = ""
        if is_generic and is_conflict:
            quals = [e["claim"].get("qualifier", "") for e in entries]
            if any(q in _GENERIC_UPPER_BOUND_QUALS for q in quals):
                max_val = vals_sorted[-1]
                max_entries = [e for e in entries
                               if e["claim"]["numeric_value"] == max_val]
                if all(e["claim"].get("qualifier", "") in _GENERIC_UPPER_BOUND_QUALS
                       for e in max_entries):
                    is_conflict = False
                    qualifier_note = (
                        "Upper-bound qualifier ('up to'/'at most') on the highest value — "
                        "lower values are compatible with the ceiling, not a conflict."
                    )
            if is_conflict and any(q in _GENERIC_APPROX_QUALS for q in quals):
                reference = abs(vals_sorted[0]) if vals_sorted[0] != 0 else 1.0
                if spread <= max(reference * 0.10, 0.15):
                    is_conflict = False
                    qualifier_note = (
                        "Approximate qualifier ('about'/'~') on one side — values agree "
                        "within the widened tolerance for an approximate figure."
                    )

        # Temporal before→after guard (v1.8.9 correction, Fix 1):
        # endpoints of one trajectory are a temporal comparison, not
        # a conflict — checked before the identity gate, because it
        # is the more specific diagnosis.
        if is_conflict:
            temporal = _temporal_comparison(key, entries, val_objs, variant, _doc_name)
            if temporal is not None:
                temporal_comparisons.append(temporal)
                continue

        # Conflict-integrity gate (v1.8.8 r3, restored v1.8.9
        # correction, Fix 3): a discrepancy under an incomplete
        # identity is never a conflict — and never an alignment
        # either. It is listed for source clarification.
        if is_conflict:
            gaps = _identity_gaps(key, entries, is_generic)
            if gaps:
                needs_source_clarification.append({
                    "entity_key":   key,
                    "entity_label": label,
                    "spread":       round(spread, 5),
                    "variant":      variant,
                    "missing":      gaps,
                    "values":       _identity_values(entries),
                    "note": (
                        f"Values differ by {spread:.3f}, but the claim identity is "
                        f"incomplete ({', '.join(gaps)} not stated, or not the same, on "
                        "every side) — the figures may describe different models, "
                        "dates or conditions. Not a conflict and not an alignment: "
                        "check each value's source span before forwarding."
                    ),
                })
                continue

        # Related properties (RC11 contract fix, R30-01): a
        # context-window group whose claims span the configured
        # facet (the shipped max_position_embeddings) and the
        # supported_max facet (the stated maximum) is not a
        # conflict — the two facets describe different properties
        # of the same window. Divert to clarification with the
        # relation named, so the group never reaches conflicts or
        # alignment. Same-facet groups are untouched and still
        # conflict when they disagree.
        if is_conflict and key == "context-window":
            _facets = {e["claim"].get("facet", "") for e in entries}
            if "configured" in _facets and "supported_max" in _facets:
                _sup = [e["claim"]["numeric_value"] for e in entries
                        if e["claim"].get("facet") == "supported_max"]
                _cfg = [e["claim"]["numeric_value"] for e in entries
                        if e["claim"].get("facet") == "configured"]
                needs_source_clarification.append({
                    "entity_key":   key,
                    "entity_label": label,
                    "relation":     "related_properties",
                    "spread":       round(spread, 5),
                    "variant":      variant,
                    "missing":      [],
                    "values":       _identity_values(entries),
                    "note": (
                        "Context window values describe different properties: "
                        f"the supported maximum is {_sup[0]:,.0f} tokens and the "
                        "shipped configuration sets max_position_embeddings to "
                        f"{_cfg[0]:,.0f}. They are not contradictory claims."
                    ),
                })
                continue

        # Generic-claim attribution (v1.8.6, P2): the orgs the compared
        # sentences actually name as asserters. When every asserter
        # names one org, the figure is repeated across sources, not
        # independently verified — say so on the entry, and once in the
        # triage summary. "Four sources repeated the vendor claim" must
        # never be phrased as "four independently verified it."
        attribution_note = ""
        attribution_orgs: List[str] = []
        if is_generic:
            attribution_orgs = sorted(
                {e["claim"].get("attribution", "") for e in entries} - {""})
            if len(attribution_orgs) == 1:
                attribution_note = (
                    f"All compared sources that name an attributor attribute this figure to "
                    f"{attribution_orgs[0]} — the figure is repeated across sources, not "
                    "independently verified."
                )
                vendor_repeat_orgs.add(attribution_orgs[0])

        entry = {
            "entity_key":   key,
            "entity_label": label,
            "spread":       round(spread, 5),
            "values":       val_objs,
            "variant":      variant,
        }
        if is_generic:
            entry["claim_kind"] = "generic_quantitative"
            entry["attribution"] = attribution_orgs
            if attribution_note:
                entry["attribution_note"] = attribution_note
            if qualifier_note:
                entry["qualifier_note"] = qualifier_note
        if key in _BENCHMARK_KEYS:
            entry["shot_count"] = next(iter(named_shots), None) if named_shots else None
            entry["evaluation_conditions"] = evaluation_note
        if variant_conditions:
            entry["variant_conditions"] = variant_conditions
            provisional_variant_comparisons.append(key)
        # v1.8.8 r3: the comparison identity, so a reader can see what
        # the values were compared AS ("" = unstated on some side).
        if key in _BENCHMARK_KEYS or key.startswith("pricing") or is_generic:
            subjects = {e["claim"].get("subject", "") for e in entries}
            if is_generic and key.count("|") == 5:
                subjects = {"" if key.split("|")[5] == "unstated" else key.split("|")[5]}
            ident = {"subject": next(iter(subjects)) if len(subjects) == 1 else ""}
            if key.startswith("pricing"):
                eras = {e["claim"].get("era", "") for e in entries}
                ident["era"] = next(iter(eras)) if len(eras) == 1 else ""
                efforts = {e["claim"].get("effort", "") for e in entries}
                if efforts != {""}:
                    ident["effort"] = next(iter(efforts)) if len(efforts) == 1 else ""
            entry["identity"] = ident

        # v1.8.10 (RC10, run-24 gap 2): a threshold and a point are
        # not an alignment, even inside tolerance. "Below 0.8" (a fleet
        # threshold) and "about 0.76" (one model's point) agree within
        # 0.04 but assert different things — the threshold bounds a
        # series, the point states one value. Route to clarification
        # instead of alignment. Both sides thresholded CAN align (two
        # ceilings agreeing); only the mixed case is diverted. A raw
        # range string ("10-14%") is the same shape — a range endpoint
        # never aligns with a point value.
        # v1.8.10a (RC10a item 7): the diversion must not call every
        # threshold-vs-point pair "compatible". A point of 0.76 IS
        # compatible with a ceiling of 0.8; a point of 0.9 is NOT — it
        # violates the ceiling. Both still route to clarification
        # (Arch: routing both there is acceptable for now), but the
        # note and the "compatible" flag now say which is which.
        if not is_conflict:
            _quals = [e["claim"].get("qualifier", "") for e in entries]
            _raws = [e["claim"].get("raw_value", "") for e in entries]
            _thr = [q in _GENERIC_THRESHOLD_QUALS for q in _quals]
            _rng = [bool(re.search(r"\d\s*[-\u2013]\s*\d", r)) for r in _raws]
            if (any(_thr) and not all(_thr)) or (any(_rng) and not all(_rng)):
                _mixed = "threshold-vs-point" if any(_thr) and not all(_thr) else "range-vs-point"
                _compatible = None
                _note = (
                    "One side states a threshold (or range) and the other a point value — "
                    "the figures are compatible but do not assert the same figure, so they "
                    "are not an alignment. Check each value's source span before forwarding."
                )
                if _mixed == "threshold-vs-point":
                    _compatible = True
                    for _te, _t in zip(entries, _thr):
                        if not _t:
                            continue
                        _bound = _te["claim"]["numeric_value"]
                        _ceiling = _te["claim"].get("qualifier", "") in _CEILING_QUALS
                        for _pe, _p in zip(entries, _thr):
                            if _p:
                                continue
                            _pv = _pe["claim"]["numeric_value"]
                            if (_ceiling and _pv > _bound) or (not _ceiling and _pv < _bound):
                                _compatible = False
                    if _compatible is False:
                        _note = (
                            "One side states a threshold and the other a point value — "
                            "and the point value VIOLATES the stated bound (it sits "
                            "outside the ceiling/floor the threshold asserts), so the "
                            "figures are NOT compatible and do not assert the same "
                            "figure. Check each value's source span before forwarding."
                        )
                _clar = {
                    "entity_key":   key,
                    "entity_label": label,
                    "spread":       round(spread, 5),
                    "variant":      variant,
                    "missing":      [_mixed],
                    "values":       _identity_values(entries),
                    "note":         _note,
                }
                if _compatible is not None:
                    _clar["compatible"] = _compatible
                needs_source_clarification.append(_clar)
                continue

        # v1.8.10a (RC10a item 4): a superlative-labelled value exceeded
        # by another value in the same group is not an agreement — a
        # close above the day's stated high contradicts the high. Only
        # when the sessions do not distinguish the two claims (same
        # session, or unstated on either side): different sessions may
        # both be correct, and those are scoped as candidates in
        # label_contradictions instead. The group is routed to
        # clarification (never an alignment); the shared entry is
        # dropped by the shared_claims_excluded gate below.
        if not is_conflict:
            _sup = _superlative_excess(entries)
            if _sup is not None:
                _le, _xe = _sup
                needs_source_clarification.append({
                    "entity_key":   key,
                    "entity_label": label,
                    "spread":       round(spread, 5),
                    "variant":      variant,
                    "missing":      ["label-contradiction"],
                    "values":       _identity_values(entries),
                    "note": (
                        f"{_doc_name(_le['doc_idx'])} calls "
                        f"{_le['claim']['numeric_value']} the day's high/peak, but "
                        f"{_doc_name(_xe['doc_idx'])} reports "
                        f"{_xe['claim']['numeric_value']} — a price higher than the "
                        "stated high in the same session. Not an agreement: check "
                        "the source spans before forwarding either figure."
                    ),
                })
                continue

        # Rounding facet (RC11 contract fix, R29-01): values that
        # differ but round to the same integer are a rounding
        # artifact, not a genuine disagreement — name it on the
        # entry so a reader sees it. Values under 20 are excluded:
        # below 20 a sub-integer spread can be a real gap (a 7.5
        # vs 7.9 benchmark score), not rounding noise.
        if (len(set(values)) > 1 and min(values) >= 20
                and len({round(v) for v in values}) == 1):
            entry["rounding_note"] = (
                f"Values differ ({min(values):g} vs {max(values):g}) but both round to "
                f"{round(max(values))}; likely a rounding artifact, not a genuine conflict."
            )

        if is_conflict:
            # v1.8.7: the "different trading sessions" note belongs to
            # MARKET entities only (WTI/Brent, S&P, Nasdaq, Treasury).
            # A benchmark or generic discrepancy is not a market
            # session — the note stays neutral there.
            if key in _MARKET_ENTITY_KEYS or key in _CRUDE_KEYS:
                entry["note"] = (
                    f"Discrepancy of {spread:.3f} between sources. "
                    "Verify publication timestamps — values may reflect different trading sessions."
                )
            else:
                entry["note"] = (
                    f"Discrepancy of {spread:.3f} between sources. "
                    "Verify publication timestamps and measurement conditions — "
                    "values may reflect different evaluation settings or versions."
                )
            conflicts.append(entry)
        else:
            alignment.append(entry)

    # ── Shared-claims integrity (v1.8.10, RC10 run-25 gap 3) ──────────
    # A claim the verdict loop disowned (routed to
    # needs_source_clarification for an incomplete identity, or by the
    # v1.8.10a superlative guard for a labelled high exceeded in its
    # own session) must not also appear in shared_claims. The shared
    # entries are appended before the verdict loop runs, so the gate
    # lives here: drop any shared entry whose key is in
    # needs_source_clarification, and record the drop so the removal
    # is auditable, not silent.
    shared_claims_excluded: List[Dict] = []
    _clarified_keys = {c["entity_key"] for c in needs_source_clarification}
    if _clarified_keys:
        _kept_shared = []
        for _sc in shared_claims:
            if _sc.get("entity_key") in _clarified_keys:
                shared_claims_excluded.append(_sc)
            else:
                _kept_shared.append(_sc)
        shared_claims = _kept_shared

    # ── Single-source headlines (v1.8.10, RC10 run-25 gap 5 / run-24) ─
    # A headline figure stated by exactly one document — a benchmark
    # score, a fraction (denominator recorded), or a perplexity
    # measurement — is flagged, not silently carried as corroborated.
    # "Headline" is by metric identity, not by position in the doc:
    # a benchmark score or a perplexity figure is the kind of number a
    # draft leans on, so a lone one must be visible as lone.
    # "Single-source" is tolerance-aware, not exact-value: 40.3 in one
    # doc and 40.33 in another are the SAME figure at different
    # precision, not two lone figures — so a value counts as
    # single-source only when no other doc states the same key within
    # tolerance. (An earlier exact-value version flagged every
    # from-to endpoint as lone, which is the opposite of the truth.)
    # The benchmark-field test is deliberately NOT here: a layers
    # count in a KingBench-naming sentence is not a headline figure.
    single_source_headlines: List[Dict] = []
    _fig_docs: Dict = {}
    _fig_claim: Dict = {}
    _key_docs: Dict = {}
    # v1.8.10a (RC10a items 1–3): a figure's identity is its key, value,
    # denominator, endpoint AND qualifier. "33.2 out of 60" and "33.2
    # out of 100" are different figures; a baseline 47.6 and an improved
    # 47.6 are different figures; "below 0.8" and "exactly 0.8" are
    # different assertions. A bare value (no denominator, no endpoint,
    # no qualifier) keeps the old two-part identity.
    for _di, _claims in enumerate(doc_claims):
        for _c in _claims:
            _fk = (_c.get("entity_key", ""), _c.get("numeric_value"),
                   _c.get("denominator", "") or "",
                   _c.get("endpoint", "") or "",
                   _c.get("qualifier", "") or "")
            _fig_docs.setdefault(_fk, set()).add(_di)
            _fig_claim.setdefault(_fk, _c)
            _key_docs.setdefault(_c.get("entity_key", ""), {}).setdefault(_di, []).append(_c)
    _prefix_docs: Dict = {}
    _bench_score_docs: Dict = {}
    for _di, _claims in enumerate(doc_claims):
        for _c in _claims:
            _kp = _c.get("entity_key", "")
            _kparts = _kp.split("|")
            if len(_kparts) == 6 and _kp.startswith("generic|"):
                _prefix_docs.setdefault("|".join(_kparts[:5]), {}).setdefault(_di, []).append(_c)
            # v1.8.10b (RC10b, run-26 gap 6): role-tolerant bench=
            # score index — a benchmark score's bench and subject,
            # ignoring the role, so a bare 12.1 and a 12.1% for the
            # same benchmark are recognised as the same figure.
            if _c.get("metric") in _SCORE_FAMILIES and "bench=" in _kp:
                _bm = re.search(r"bench=([^;|]+)", _kp)
                if _bm:
                    _bench_score_docs.setdefault(_bm.group(1), {}).setdefault(_di, []).append(_c)
    for (_fk, _docs) in sorted(_fig_docs.items(), key=lambda kv: str(kv[0])):
        if len(_docs) != 1:
            continue
        _c = _fig_claim[_fk]
        # v1.8.10b (RC10b, run-26 gap 6): two new headline arms. A
        # percentage whose span or label names a rate ("44.8% broader
        # flag-capture rate", "success rate") is the kind of number a
        # draft leans on, exactly like a benchmark score — the old
        # rule needed a denominator, a mapped benchmark key, or a
        # perplexity metric, so the lone 44.8% rate was invisible.
        # And a generic score whose key carries a bench= (an unmapped
        # benchmark score from the generic fallback, including the
        # pipe-table rows) is a headline figure too — the mapped
        # _BENCHMARK_KEYS arm never covered it, so a lone table value
        # was never flagged. One exclusion: a number that appears in
        # its own span as the denominator of an "out of" phrase
        # ("scored 33.2 out of 60") is the scale, not a score — the
        # generic pass mints the 60 as its own claim, and flagging it
        # as a "KingBench score 60.0" headline would misread the
        # denominator as a result. The 33.2 itself is still flagged
        # (it carries the denominator, first arm above).
        _val_txt = (str(int(_fk[1])) if float(_fk[1]).is_integer()
                    else str(_fk[1]))
        _is_denominator = bool(re.search(
            r"out of\s+" + re.escape(_val_txt) + r"(?![0-9.])",
            _c.get("span", "") or "", re.I))
        _headline = bool(_c.get("denominator")) \
            or _fk[0] in _BENCHMARK_KEYS \
            or _c.get("metric") == "perplexity" \
            or (_c.get("unit") == "percent" and re.search(
                r"\brate\b",
                (_c.get("span", "") or "") + " " + (_c.get("entity_label", "") or ""),
                re.I)) \
            or ("bench=" in _fk[0] and _c.get("metric") in _SCORE_FAMILIES
                and not _is_denominator) \
            or (_c.get("metric") in _SCORE_FAMILIES
                and 0 < float(_fk[1]) <= 1.0 and not _is_denominator
                and re.search(r"\bscore\b",
                              (_c.get("span", "") or "")
                              + " " + (_c.get("entity_label", "") or ""), re.I))
        if not _headline:
            continue
        # Tolerance-aware: another doc stating the same figure within
        # tolerance makes this figure multi-source, whatever the exact
        # decimals say. Corroboration requires the SAME figure, not
        # merely a nearby number — so the other claim must agree on
        # denominator and endpoint, and on assertion type: a
        # threshold-qualified value on the other side does not count
        # (a ceiling, "below 0.8", is not the same figure as a point,
        # 0.819, even when numerically close), and neither does a
        # point value when THIS figure is threshold-qualified (a point
        # cannot corroborate a ceiling — the qualifier symmetry Arch
        # asked for). Two claims with the same value, denominator,
        # endpoint and qualifier at different precision (40.3 vs 40.33)
        # are still the same figure.
        _multi = False
        _focal_thr = _fk[4] in _GENERIC_THRESHOLD_QUALS
        for _odi, _oclaims in _key_docs.get(_fk[0], {}).items():
            if _odi in _docs:
                continue
            for _oc in _oclaims:
                if _oc.get("qualifier", "") in _GENERIC_THRESHOLD_QUALS:
                    continue
                if _focal_thr:
                    continue
                if (_oc.get("denominator", "") or "") != _fk[2]:
                    continue
                if not _endpoint_compatible((_oc.get("endpoint", "") or ""), _fk[3]):
                    continue
                if _generic_close(_oc.get("numeric_value", 0), _fk[1]):
                    _multi = True
                    break
            if _multi:
                break
        # Same-figure test for the two corroboration arms below. The
        # merge matches VALUES exactly (a value stated by 2+ docs is
        # its own aligned group; any other value splits out as a
        # unique), so corroboration here must mean the same value at
        # a different precision — NOT merely a nearby number.
        # _generic_close is too loose for this: its +-0.15 absolute
        # window for values under 20 let the OpenAI primary's 0.76
        # log-perplexity threshold "corroborate" ExplainX's 0.819
        # MAI-2 figure (7.7% apart, different figures the merge
        # keeps apart), which silently dropped the run-24 MAI-2 0.819
        # single-source headline. A 1% relative window covers
        # rounding-precision restatements (40.3 vs 40.33; 4,200 vs
        # 4,234) and excludes genuinely different figures.
        def _same_figure(a: float, b: float) -> bool:
            ref = max(abs(a), abs(b))
            return abs(a - b) <= max(ref * 0.01, 0.001)

        # v1.8.10b (RC10b, run-26 gaps 5/6): subject-tolerant
        # corroboration for generic keys. The merge attaches an
        # unstated-subject claim to the one stated group whose value
        # matches — so a figure stated with a subject in one doc and
        # without one in another IS the same figure, and the stated
        # side is not single-source. Without this, the bench= arm
        # above would flag the CellCog table's Terminal-Bench 24.2
        # (subject swe-2) as single-source even though DevPlace and
        # Unite.AI state the same 24.2 prose-unstated. An unstated
        # claim corroborates only under the merge's own uniqueness
        # rule: no competing stated subject states the same figure
        # (same prefix, same value) anywhere else.
        # The mirror case: an UNSTATED focal figure is corroborated
        # when exactly one stated subject states the same figure —
        # Unite.AI's unstated FrontierCode 41.3 is the CellCog
        # table's swe-2-1 41.3, not a lone figure. Two matching
        # stated subjects is ambiguous, and the flag stands.
        if not _multi and _fk[0].startswith("generic|"):
            _parts = _fk[0].split("|")
            if len(_parts) == 6:
                _prefix = "|".join(_parts[:5])
                _fsubj = _parts[5]
                _focal_thr2 = _focal_thr
                for _odi, _oclaims in _prefix_docs.get(_prefix, {}).items():
                    if _odi in _docs:
                        continue
                    for _oc in _oclaims:
                        if _oc.get("qualifier", "") in _GENERIC_THRESHOLD_QUALS:
                            continue
                        if _focal_thr2:
                            continue
                        if (_oc.get("denominator", "") or "") != _fk[2]:
                            continue
                        if not _endpoint_compatible((_oc.get("endpoint", "") or ""), _fk[3]):
                            continue
                        if not _same_figure(_oc.get("numeric_value", 0), _fk[1]):
                            continue
                        _osubj = _oc.get("entity_key", "").split("|")
                        if len(_osubj) != 6:
                            continue
                        _os = _osubj[5]
                        if _fsubj != "unstated":
                            # Stated focal: an unstated claim in
                            # another doc corroborates, unless a
                            # competing stated subject states the
                            # same figure.
                            if _os != "unstated":
                                continue
                            _competing = False
                            # v1.8.10b-first-party-rc10c (item 4): the
                            # competing-subject search includes the
                            # focal doc's own table. The old skip
                            # ("if _cdi in _docs: continue") made a
                            # same-table competitor invisible, so one
                            # unstated prose figure "corroborated"
                            # BOTH Grok 73.4 and Muse 73.41 in the
                            # CellCog table while the merge refused
                            # to attach it to either (two matching
                            # stated subjects) — the flag dropped
                            # where the merge refused to attach. The
                            # focal claim itself can never count as
                            # its own competitor: its subject is
                            # excluded by the check below.
                            for _cdi, _cclaims in _prefix_docs.get(_prefix, {}).items():
                                for _cc in _cclaims:
                                    _csubj = _cc.get("entity_key", "").split("|")
                                    if len(_csubj) == 6 \
                                            and _csubj[5] not in ("unstated", _fsubj) \
                                            and _same_figure(_cc.get("numeric_value", 0), _fk[1]):
                                        _competing = True
                            if not _competing:
                                _multi = True
                                break
                        else:
                            # Unstated focal: a stated claim in
                            # another doc corroborates, but only
                            # when exactly one stated subject
                            # matches (the merge's uniqueness rule).
                            if _os == "unstated":
                                continue
                            _match_subjects = set()
                            # v1.8.10b-first-party-rc10c (item 4): the
                            # match-subject search includes the focal
                            # doc too — a same-table second subject
                            # makes the unstated figure ambiguous
                            # under the merge's own uniqueness rule,
                            # so the flag must stand. The focal claim
                            # itself is unstated and never counts.
                            for _cdi, _cclaims in _prefix_docs.get(_prefix, {}).items():
                                for _cc in _cclaims:
                                    _csubj = _cc.get("entity_key", "").split("|")
                                    if len(_csubj) == 6 and _csubj[5] != "unstated" \
                                            and _same_figure(_cc.get("numeric_value", 0), _fk[1]):
                                        _match_subjects.add(_csubj[5])
                            if len(_match_subjects) == 1:
                                _multi = True
                                break
                    if _multi:
                        break
        # v1.8.10b (RC10b, run-26 gap 6): role-tolerant corroboration
        # for bench= scores. A bare 12.1 and a 12.1% for the same
        # benchmark and subject are the same figure — the role split
        # (measurement vs percentage) is about the % sign, not a
        # different measurement — so CellCog's bare ExploitGym 12.1
        # is corroborated by DevPlace's and Unite.AI's 12.1%, and
        # must not be flagged single-source. The subject rules are
        # the same as the arm above (same subject, or an unstated
        # claim with no competing stated subject, or exactly one
        # stated subject for an unstated focal figure); only the role
        # is ignored.
        if not _multi and _c.get("metric") in _SCORE_FAMILIES and "bench=" in _fk[0]:
            _fbm = re.search(r"bench=([^;|]+)", _fk[0])
            _fparts = _fk[0].split("|")
            if _fbm and len(_fparts) == 6:
                _fbench = _fbm.group(1)
                _fsubj = _fparts[5]
                for _odi, _oclaims in _bench_score_docs.get(_fbench, {}).items():
                    if _odi in _docs:
                        continue
                    for _oc in _oclaims:
                        if _oc.get("qualifier", "") in _GENERIC_THRESHOLD_QUALS:
                            continue
                        if _focal_thr:
                            continue
                        if (_oc.get("denominator", "") or "") != _fk[2]:
                            continue
                        if not _endpoint_compatible((_oc.get("endpoint", "") or ""), _fk[3]):
                            continue
                        if not _same_figure(_oc.get("numeric_value", 0), _fk[1]):
                            continue
                        _osubj = _oc.get("entity_key", "").split("|")
                        if len(_osubj) != 6:
                            continue
                        _os = _osubj[5]
                        if _fsubj != "unstated":
                            if _os == _fsubj:
                                _multi = True
                                break
                            if _os != "unstated":
                                continue
                            _competing = False
                            # v1.8.10b-first-party-rc10c (item 4): same
                            # fix as the subject-tolerant arm above —
                            # the competing-subject search includes the
                            # focal doc's own table, so a same-table
                            # competitor is visible and the flag stands
                            # where the merge refuses to attach.
                            for _cdi, _cclaims in _bench_score_docs.get(_fbench, {}).items():
                                for _cc in _cclaims:
                                    _csubj = _cc.get("entity_key", "").split("|")
                                    if len(_csubj) == 6 \
                                            and _csubj[5] not in ("unstated", _fsubj) \
                                            and _same_figure(_cc.get("numeric_value", 0), _fk[1]):
                                        _competing = True
                            if not _competing:
                                _multi = True
                                break
                        else:
                            if _os == "unstated":
                                # Both sides unstated: the same
                                # figure stated twice without a
                                # subject (CellCog's bare ExploitGym
                                # 12.1 and DevPlace's 12.1%) — no
                                # competing subject can confuse them.
                                _multi = True
                                break
                            _match_subjects = set()
                            # v1.8.10b-first-party-rc10c (item 4): same
                            # fix as the subject-tolerant arm above —
                            # the match-subject search includes the
                            # focal doc, so a same-table second subject
                            # keeps the flag standing.
                            for _cdi, _cclaims in _bench_score_docs.get(_fbench, {}).items():
                                for _cc in _cclaims:
                                    _csubj = _cc.get("entity_key", "").split("|")
                                    if len(_csubj) == 6 and _csubj[5] != "unstated" \
                                            and _same_figure(_cc.get("numeric_value", 0), _fk[1]):
                                        _match_subjects.add(_csubj[5])
                            if len(_match_subjects) == 1:
                                _multi = True
                                break
                    if _multi:
                        break
        if _multi:
            continue
        _ssh = {
            "entity_key":   _fk[0],
            "entity_label": _c.get("entity_label", ""),
            "value":        _fk[1],
            "unit":         _c.get("unit", ""),
            "denominator":  _fk[2],
            "found_in":     _doc_name(next(iter(_docs))),
            "span":         (_c.get("span", "") or _c.get("context", ""))[:200],
            "note": (
                "Headline figure stated by exactly one document — do not present as "
                "corroborated; verify against a second source before forwarding."
            ),
        }
        if _fk[3]:
            _ssh["endpoint"] = _fk[3]
        if _fk[4]:
            _ssh["qualifier"] = _fk[4]
        single_source_headlines.append(_ssh)

    # ── Label contradictions (v1.8.10, RC10 run-23 gap 2) ──────────────
    # A superlative label ("intraday high", "intraday peak", "day
    # high", "record high") attached to a value that another value in
    # the same group exceeds is contradicted — the "high" cannot be
    # lower than another observed price in the same series. Narrow by
    # design: only superlative labels, only the same entity key, only
    # when the excess is beyond the claim's tolerance. The label is
    # read from the ~40 chars before the value in the claim's own
    # span, so a span naming two values ("opened at $111.50, then
    # climbed to an intraday peak of $114.99") attributes each label
    # to its own value.
    # v1.8.10a (RC10a items 4–5): two corrections. First, an
    # explicitly-quoted currency price gets ZERO tolerance — 2% of a
    # $100 price is $2, enough to hide a real contradiction (a $100.00
    # intraday high against a $101.50 close IS a contradiction, not an
    # agreement). Second, every entry is a CANDIDATE: a "high" from
    # Monday and a higher price from Tuesday can both be correct, so
    # the entry carries the sessions (and the unit and instrument) and
    # a status — "confirmed" only when the sessions do not distinguish
    # the claims (same session, or unstated on either side), otherwise
    # "candidate". Until a session check proves otherwise, a label
    # contradiction is a candidate inconsistency requiring inspection,
    # not an established factual contradiction.
    label_contradictions: List[Dict] = []
    _label_groups: Dict = {}
    for _di, _claims in enumerate(doc_claims):
        for _c in _claims:
            _label_groups.setdefault(_c.get("entity_key", ""), []).append((_di, _c))
    for _lk, _lentries in sorted(_label_groups.items()):
        _lvals = sorted({_c.get("numeric_value") for _, _c in _lentries
                         if _c.get("numeric_value") is not None})
        if len(_lvals) < 2:
            continue
        for _di, _c in _lentries:
            _v = _c.get("numeric_value")
            if _v is None:
                continue
            _span = _c.get("span", "") or _c.get("context", "")
            if not _span:
                continue
            _label = _superlative_label_in_span(
                _span, str(_c.get("raw_value", "") or _v), _v)
            if _label is None:
                continue
            _tol = _label_excess_tolerance(_c)
            for _hv in _lvals:
                if _hv <= _v:
                    continue
                if _hv - _v <= _tol:
                    continue
                _hex = next((_d, _cc) for _d, _cc in _lentries
                            if _cc.get("numeric_value") == _hv)
                _hspan = _hex[1].get("span", "") or _hex[1].get("context", "")
                _sess = _session_marker(_span)
                _hsess = _session_marker(_hspan)
                _same_session = (not _sess) or (not _hsess) or (_sess == _hsess)
                _status = "confirmed" if _same_session else "candidate"
                label_contradictions.append({
                    "entity_key":   _lk,
                    "entity_label": _c.get("entity_label", ""),
                    "status":       _status,
                    "unit":         _c.get("unit", ""),
                    "instrument":   _c.get("subject", "") or _c.get("entity_label", ""),
                    "superlative_value": {
                        "source": _doc_name(_di), "value": _v,
                        "label": _label,
                        "session": _sess,
                        "span": _span[:200],
                    },
                    "exceeding_value": {
                        "source": _doc_name(_hex[0]), "value": _hv,
                        "session": _hsess,
                        "span": _hspan[:200],
                    },
                    "note": (
                        f"{_doc_name(_di)} calls {_v} the day's high/peak, but "
                        f"{_doc_name(_hex[0])} reports {_hv} — a price higher than the "
                        "stated high."
                        + (
                            " Same session, so the 'high' label is contradicted; "
                            "check the source spans before forwarding either figure."
                            if _same_session else
                            " Different sessions, so both may be correct — the "
                            "'high' is only a candidate inconsistency, not an "
                            "established contradiction; check the sessions and the "
                            "source spans before forwarding either figure."
                        )
                    ),
                })
                break

    # ── Temporal double-count note (v1.8.9 correction, Fix 1) ──────────
    # The baseline endpoint of a temporal pair may ALSO be aligned
    # under another metric (Nov 9: 0.330 aligns as `score` from the
    # Figure-3 alt text while the pair mints it under `memory`). Name
    # that overlap on the temporal entry so the figure is not silently
    # double-counted under two metrics. The figure still appears in
    # both groups' shared claims — removing it from either group is an
    # extraction-level dedup, not a compare-verdict call — but the
    # verdict no longer treats it as a conflict, and the overlap is
    # visible here.
    for _t in temporal_comparisons:
        _subj = _t["entity_key"].split("|")[-1] if "|" in _t["entity_key"] else ""
        _t["also_aligned_as"] = sorted({
            _a["entity_key"] for _a in alignment
            if _subj and _a["entity_key"] != _t["entity_key"]
            and _a["entity_key"].split("|")[-1] == _subj
            and any(_v["value"] == _t["before"]["value"]
                    for _v in _a.get("values", []))
        }) if _subj else []

    # ── Bare-cost cross-subject unit check (Worker B, v1.8.9 correction)
    # The per-key unit guard above only fires inside one key's group,
    # and generic cost keys carry the subject — so a bare cost parsed
    # as a count ("about $75 billion" mints unit "count") and a bare
    # cost parsed as dollars ("$14.83", unit "$") sit under different
    # subject keys and the $/count mismatch live v1.8.8 reported is
    # lost, even though both claims are the same bare-cost identity
    # (generic|cost|cost, no benchmark, no per-unit denominator).
    # This pass restores that classification WITHOUT de-attributing
    # either side: it pools the bare-cost claims across subject
    # variants of the one identity and, when 2+ docs report it in
    # different units, records one unit_mismatches entry under the
    # unstated key (the live v1.8.8 key). The claims themselves stay
    # where the group loop put them (uniques, never aligned, never a
    # conflict) — only the mismatch classification is restored.
    # Scoped to bare generic costs on purpose: a per-task or
    # bench-attached cost is a different identity and must never be
    # pooled here.
    _bare_cost: List[Dict] = []
    for _di, _claims in enumerate(doc_claims):
        for _c in _claims:
            if _c.get("claim_kind") != "generic_quantitative":
                continue
            _parts = _c.get("entity_key", "").split("|")
            if len(_parts) == 6 and _parts[1] == "cost" and _parts[2] == "cost" \
                    and _parts[3] == "" and _parts[4] == "":
                _bare_cost.append({"doc_idx": _di, "claim": _c})
    # One representative per doc (the first bare-cost claim in doc
    # order) — the mismatch is "same entity, different units across
    # sources", so one value per source is the entry, not every bare
    # cost in the packet. This mirrors live v1.8.8, whose entry
    # carried exactly the two compared values ($75 billion vs $14.83).
    _bc_by_doc: Dict[int, Dict] = {}
    for _e in _bare_cost:
        _bc_by_doc.setdefault(_e["doc_idx"], _e)
    _bc_reps = list(_bc_by_doc.values())
    _bare_units = {_e["claim"].get("unit", "") for _e in _bc_reps} - {""}
    if len(_bare_units) > 1 and len(_bc_reps) >= 2:
        _bc_vals = []
        for _e in _bc_reps:
            _c = _e["claim"]
            _vo = {"source": _doc_name(_e["doc_idx"]), "value": _c["numeric_value"],
                   "unit": _c["unit"], "raw": _c["raw_value"],
                   "version": _c.get("version", ""),
                   "shot_count": _c.get("shot_count"),
                   "variant": _c.get("variant", ""),
                   "span": _c.get("span", ""),
                   "metric": _c.get("metric", ""),
                   "benchmark": _c.get("benchmark", ""),
                   "context": _c.get("context", ""),
                   "qualifier": _c.get("qualifier", ""),
                   "time": _c.get("time", ""),
                   "attribution": _c.get("attribution", "")}
            _bc_vals.append(_vo)
        unit_mismatches.append({
            "entity_key":   "generic|cost|cost|||unstated",
            "entity_label": "cost",
            "units":        sorted(_bare_units),
            "values":       _bc_vals,
            "variant":      "",
            "note": (
                "Same entity reported in different units across sources "
                "(e.g. a count vs a percentage) — values are not directly "
                "comparable. Do not read as a conflict or an alignment."
            ),
        })

    # ── Cross-unit speed-ratio checks + separability (v1.8.9) ─────────
    # Built from the raw claims, not the groups: multipliers were
    # routed out of the group loop above, and separability groups
    # ranked scores by benchmark with their stated margins.
    speed_ratio_checks = _speed_ratio_checks(
        multiplier_entries, doc_claims, _doc_name)
    separability = _separability_report(doc_claims, _doc_name)
    headline_weighting = _headline_weighting(headline_entries, _doc_name)

    # ── Date claims (Sieve gap 2026-11-02) ───────────────────────────────
    # Dates are claims too, and rollout stories live on them. Exact dates
    # shared across docs align; years shared across docs align at year
    # granularity; differing dates are NOT conflicts — different events
    # legitimately have different dates, so a date in one doc only is
    # unique, never a discrepancy.
    date_map: Dict[str, List[Dict]] = {}
    for doc_idx, claims in enumerate(doc_dates):
        for claim in claims:
            date_map.setdefault(claim["date_key"], []).append(
                {"doc_idx": doc_idx, "claim": claim})
    shared_dates: List[Dict] = []
    shared_years: List[Dict] = []
    unique_dates: List[Dict] = []
    for date_key, entries in date_map.items():
        doc_names = [_doc_name(e["doc_idx"]) for e in entries]
        raws = [e["claim"]["raw"] for e in entries]
        kind = entries[0]["claim"]["kind"]
        # v1.8.6, P5: per-document roles for the date, so a caller can
        # tell a shared published date from a shared fetched header.
        # Year claims carry no role (the year pass has no label cues).
        roles = {
            _doc_name(e["doc_idx"]): sorted(e["claim"].get("date_roles", ["unknown"]))
            for e in entries
        }
        entry = {
            "date_key":  date_key,
            "kind":      kind,
            "found_in":  doc_names,
            "raw":       raws,
            "roles":     roles,
        }
        if len(entries) == 1:
            unique_dates.append(entry)
        elif kind in ("date", "month", "month-day"):
            # Gaps build 2026-12-06 (G9c): a shared month-year date
            # ("2027-01") is a shared date, not a shared year.
            # Gaps build 2026-12-10: a shared month-day ("10-09")
            # is a shared date too — a day, not a year.
            shared_dates.append(entry)
        else:
            shared_years.append(entry)

    # Gaps build 2026-12-10 (run-40 gap 2): shared_years derived
    # from shared full dates. "2026" appears in all four run-40
    # docs, but only inside full dates — the year pass never mints
    # it (a full date's year is part of that date, not a separate
    # year claim), so shared_years stayed empty even though the
    # year is genuinely shared. A derived year is added only when
    # no bare-year claim for that year already exists in
    # shared_years, and it is marked derived_from so a reader can
    # tell it is not a bare-year attestation — the year was stated
    # inside the listed full dates, not on its own.
    _derived_year_docs: Dict[str, set] = {}
    _derived_year_dates: Dict[str, List[str]] = {}
    for _sd in shared_dates:
        if _sd["kind"] != "date":
            continue
        _y = _sd["date_key"][:4]
        _derived_year_docs.setdefault(_y, set()).update(_sd["found_in"])
        _derived_year_dates.setdefault(_y, []).append(_sd["date_key"])
    _existing_years = {e["date_key"] for e in shared_years}
    for _y in sorted(_derived_year_docs):
        if _y in _existing_years:
            continue
        if len(_derived_year_docs[_y]) < 2:
            continue
        shared_years.append({
            "date_key": _y,
            "kind": "year",
            "found_in": sorted(_derived_year_docs[_y]),
            "raw": sorted(set(_derived_year_dates[_y])),
            "roles": {},
            "derived_from": "shared_dates",
        })

    # Follow-up source suggestions, gated (Arch review 2026-11-05,
    # v1.8.1, gap 5): a recommended follow-up source must be traceable
    # to a supported entity AND a relevant claim. Eligibility is
    # derived from the entities that actually appear in the compared
    # output — shared/unique claims, alignment, conflicts, mismatches —
    # never from raw extraction alone, so a dropped false entity (the
    # Nov 5 Dow) cannot smuggle a market-data recommendation into the
    # result. Each suggestion carries its trace: the entity keys that
    # support it. A small additional guard, not a new recommendation
    # engine.
    compared_entity_keys = (
        {c["entity_key"] for c in shared_claims}
        | {c["entity_key"] for c in unique_claims}
        | {c["entity_key"] for c in alignment}
        | {c["entity_key"] for c in conflicts}
        | {m["entity_key"] for m in unit_mismatches}
        | {m["entity_key"] for m in version_mismatches}
        | {m["entity_key"] for m in denominator_mismatches}
        | {m["entity_key"] for m in evaluation_setting_mismatches}
        | {m["entity_key"] for m in variant_mismatches}
        | {m["entity_key"] for m in benchmark_mismatches}
    )
    follow_up: List[str] = []
    follow_up_trace: List[Dict] = []

    def _suggest(keys, text: str) -> None:
        hit = sorted(compared_entity_keys & set(keys))
        if hit:
            follow_up.append(text)
            follow_up_trace.append({"source": text, "entity_keys": hit})

    _suggest({"10yr-treasury-yield", "2yr-treasury-yield",
              "5yr-treasury-yield", "30yr-treasury-yield"},
             "US Treasury (treasurydirect.gov) — authoritative daily yield curve data")
    _suggest({"wti-crude", "brent-crude"},
             "EIA (eia.gov) — US and international crude pricing / inventory")
    _suggest({"cpi", "ppi", "jobless-claims", "retail-sales"},
             "BLS (bls.gov) — CPI, PPI, jobless claims primary releases")
    _suggest({"sp500", "nasdaq", "dow", "russell2000", "vix"},
             "Exchange closing prices (NYSE, Nasdaq) — authoritative end-of-day data")

    # Triage summary
    n_conflicts = len(conflicts)
    n_shared    = len(shared_claims)
    n_mismatches = len(presence_absence_mismatches)
    n_unit_mismatches = len(unit_mismatches)
    n_version_mismatches = len(version_mismatches)
    n_setting_mismatches = len(evaluation_setting_mismatches)
    n_variant_mismatches = len(variant_mismatches)
    n_benchmark_mismatches = len(benchmark_mismatches)
    n_vendor_repeat = sum(
        1 for c in alignment + conflicts if c.get("attribution_note")
    )
    n_shared_dates = len(shared_dates) + len(shared_years)
    timeline_notes = reconcile_timelines(analyzed_docs)
    # Agreement status (Arch review 2026-11-04): zero conflicts must not
    # imply agreement when nothing was actually compared. Only claims
    # that went through alignment/conflict comparison count as
    # comparable; unit/version mismatches are explicitly NOT comparable.
    comparable_claims = len(alignment) + len(conflicts)
    if conflicts:
        agreement_status = "conflicts_present"
    elif alignment:
        agreement_status = "aligned"
    else:
        agreement_status = "not_established"
    n_clarify = len(needs_source_clarification)
    if n_conflicts > 0:
        triage_summary = (
            f"{n_conflicts} numeric conflict(s) detected across "
            f"{len(analyzed_docs)} documents with {n_shared} shared claim(s). "
            "Verify publication timestamps and benchmark definitions before forwarding."
        )
    elif n_clarify > 0:
        triage_summary = (
            f"No confirmed conflicts across {len(analyzed_docs)} documents: "
            f"{len(alignment)} claim group(s) align within tolerance."
        )
    elif n_shared > 0:
        triage_summary = (
            f"No conflicts found in {n_shared} shared numeric claim(s) across "
            f"{len(analyzed_docs)} documents. Values align within tolerance."
        )
    else:
        triage_summary = (
            f"No overlapping numeric claims found across "
            f"{len(analyzed_docs)} documents."
        )
    # v1.8.8 r4 (restored v1.8.9 correction, Fix 3): agreement_status
    # "aligned" must never read as a clean bill of health while
    # comparisons sit unresolved. The flag is additive (the enum is
    # unchanged) and is stated here, immediately next to the headline,
    # so a skimming reader cannot mistake "aligned" for "nothing left
    # open".
    n_notcmp = len(not_comparable)
    has_unresolved_comparisons = bool(n_clarify or n_notcmp)
    if has_unresolved_comparisons:
        triage_summary += (
            f" UNRESOLVED: {n_clarify} discrepancy(ies) need source clarification, "
            f"{n_notcmp} claim key(s) are not comparable — agreement_status "
            f"'{agreement_status}' covers only the claims that were actually compared, "
            "not these. See needs_source_clarification and not_comparable."
        )
    if n_clarify > 0:
        missing_fields = sorted({g for c in needs_source_clarification for g in c["missing"]})
        triage_summary += (
            f" {n_clarify} discrepancy(ies) need source clarification: the values "
            f"differ, but the claim identity is incomplete ({', '.join(missing_fields)}) "
            "— not a conflict, not agreement. See needs_source_clarification."
        )
    if not_comparable:
        triage_summary += (
            f" {len(not_comparable)} claim key(s) held several identities (model / era / "
            "thinking level) — compared only within each identity. See not_comparable."
        )
    if temporal_comparisons:
        triage_summary += (
            f" {len(temporal_comparisons)} temporal comparison(s): a before→after pair "
            "(baseline → later state) was recognised as one trajectory, not a conflict "
            "and not an alignment of equal values. See temporal_comparisons."
        )
    if n_mismatches > 0:
        triage_summary += (
            f" {n_mismatches} presence/absence mismatch(es): an entity present "
            "in one source is explicitly absent in another — check scope "
            "before forwarding."
        )
    if n_unit_mismatches > 0:
        triage_summary += (
            f" {n_unit_mismatches} unit mismatch(es): same entity in different "
            "units across sources — not comparable, not a conflict."
        )
    if n_version_mismatches > 0:
        triage_summary += (
            f" {n_version_mismatches} version mismatch(es): same benchmark in "
            "different versions across sources — not comparable, not a conflict."
        )
    n_denominator_mismatches = len(denominator_mismatches)
    if n_denominator_mismatches > 0:
        triage_summary += (
            f" {n_denominator_mismatches} denominator mismatch(es): same benchmark "
            "with different denominators across sources — not comparable, not "
            "a conflict."
        )
    if n_setting_mismatches > 0:
        triage_summary += (
            f" {n_setting_mismatches} evaluation-setting mismatch(es): same benchmark "
            "evaluated under different shot counts — not comparable, not a conflict."
        )
    if n_variant_mismatches > 0:
        triage_summary += (
            f" {n_variant_mismatches} variant mismatch(es): same benchmark in "
            "different variants across sources — not comparable, not a conflict."
        )
    if n_benchmark_mismatches > 0:
        triage_summary += (
            f" {n_benchmark_mismatches} benchmark mismatch(es): same generic identity "
            "reported under different named benchmarks — not comparable, not a conflict."
        )
    if n_vendor_repeat > 0:
        triage_summary += (
            f" {n_vendor_repeat} shared generic claim(s) repeat figures attributed to a "
            f"single originator ({', '.join(sorted(vendor_repeat_orgs))}) — repetition "
            "across sources, not independent verification."
        )
    n_provisional = sum(
        1 for c in alignment + conflicts
        if "provisional" in c.get("evaluation_conditions", "")
    )
    if n_provisional > 0:
        triage_summary += (
            f" {n_provisional} provisional comparison(s): shot counts unstated on "
            "one or both sides — see evaluation_conditions on the entries."
        )
    if provisional_variant_comparisons:
        triage_summary += (
            f" {len(provisional_variant_comparisons)} provisional variant comparison(s): "
            "variant stated on one side and unstated on the other — see "
            "variant_conditions on the entries."
        )
    if dropped_market_claims:
        triage_summary += (
            f" {len(dropped_market_claims)} market-entity claim(s) dropped: the entity "
            "fired without positive market context in the document — see "
            "dropped_market_claims."
        )
    if unmatched_claims:
        triage_summary += (
            f" {len(unmatched_claims)} claim(s) abstained: a price minted with no "
            "resolvable tier — fail-closed, never compared. See unmatched_claims "
            "for the spans and reasons."
        )
    if speed_ratio_checks:
        assessed = {"within_tolerance", "outside_tolerance", "mixed"}
        checked = sum(c["verdict"] in assessed for c in speed_ratio_checks)
        flagged = sum(c["verdict"] in {"outside_tolerance", "mixed"}
                      for c in speed_ratio_checks)
        pending = len(speed_ratio_checks) - checked
        triage_summary += (
            f" Speed multipliers: {checked} assessed against measured durations, "
            f"{pending} without a determinate check."
        )
        if checked:
            triage_summary += f" Of those assessed, {flagged} outside tolerance or mixed."
        triage_summary += (
            " See speed_ratio_checks for reasons. Multipliers carry no factual agreement credit."
        )
    if separability:
        _src_notsep = sum(1 for s in separability
                          if s["verdict"] in ("not_separable", "mixed"))
        triage_summary += (
            f" {len(separability)} separability report(s): ranked scores "
            "checked against a stated uncertainty — "
            f"{_src_notsep} with ranks inside the margin (not separable). "
            "See separability; the layers are stacked for the reader to "
            "choose a source direction."
        )
    if revision_notes:
        triage_summary += (
            f" {len(revision_notes)} revision(s): a board value was revised "
            "(see revision_notes) — a revision is not agreement, and is "
            "not counted as one."
        )
    if headline_weighting:
        _n_figs = sum(len(h["figures"]) for h in headline_weighting)
        triage_summary += (
            f" {len(headline_weighting)} document(s) headline {_n_figs} figure(s) "
            "(see headline_weighting): a headlined figure is bias/audience "
            "signal — weighted low for information quality, never counted as "
            "factual agreement."
        )
    low_coverage = [c for c in extraction_coverage if c["coverage"] < 0.5]
    if low_coverage:
        triage_summary += (
            f" Extraction coverage below half in {len(low_coverage)} document(s) "
            f"({', '.join(c['source'] for c in low_coverage)}): headline numeric "
            "claims may be unextracted — a recall defect, not evidence of "
            "agreement or disagreement. See extraction_coverage."
        )
    if n_shared_dates > 0:
        triage_summary += (
            f" {n_shared_dates} shared date claim(s) across documents."
        )
    if timeline_notes:
        triage_summary += (
            f" {len(timeline_notes)} timeline reconciliation note(s): shared-year "
            "dates differ in precision — see timeline_reconciliation, not conflicts."
        )
    if comparable_claims == 0:
        triage_summary += (
            " No comparable claims were extracted, so no agreement is "
            "established — zero conflicts here means no detected "
            "disagreement, not agreement."
        )

    from statistical_evidence import statistics, passage_evidence
    statistical_documents = []
    for idx, doc in enumerate(analyzed_docs):
        body = doc.get("text", "")
        rows = statistics(body)
        receipt = passage_evidence(body, doc.get("source_url", ""), doc.get("source_type", "auto"), rows, _doc_name(idx))
        if receipt is None and not rows and doc.get("source_type") in ("primary", "official") and doc.get("source_url"):
            from signal_sieve import analyze
            receipt = analyze(body, source_type=doc["source_type"], source_name=_doc_name(idx),
                              source_url=doc["source_url"]).get("passage_evidence")
        if rows or receipt:
            statistical_documents.append(dict(document_index=idx, source=_doc_name(idx),
                                              statistical_claims=rows, passage_evidence=receipt))
    return {
        "statistical_documents": statistical_documents,
        "doc_count":         len(analyzed_docs),
        "shared_claims":     shared_claims,
        "shared_claims_excluded": shared_claims_excluded,
        "single_source_headlines": single_source_headlines,
        "label_contradictions": label_contradictions,
        "unique_claims":     unique_claims,
        "conflicts":         conflicts,
        "alignment":         alignment,
        "owner_unclear":     owner_unclear,
        "unit_mismatches":   unit_mismatches,
        "version_mismatches": version_mismatches,
        "denominator_mismatches": denominator_mismatches,
        "evaluation_setting_mismatches": evaluation_setting_mismatches,
        "variant_mismatches": variant_mismatches,
        "benchmark_mismatches": benchmark_mismatches,
        "not_comparable":      not_comparable,
        "temporal_comparisons": temporal_comparisons,
        "needs_source_clarification": needs_source_clarification,
        "era_suggestions": [hint for idx, doc in enumerate(analyzed_docs)
                            for hint in _era_suggestions(doc.get("text", ""), _doc_name(idx), idx)],
        "speed_ratio_checks": speed_ratio_checks,
        "separability":      separability,
        "revision_notes":    revision_notes,
        "headline_weighting": headline_weighting,
        "shared_dates":      shared_dates,
        "shared_years":      shared_years,
        "unique_dates":      unique_dates,
        "timeline_reconciliation": timeline_notes,
        "agreement_status":  agreement_status,
        "has_unresolved_comparisons": has_unresolved_comparisons,
        "comparable_claims": comparable_claims,
        "presence_absence_mismatches": presence_absence_mismatches,
        "presence_status":   presence_status,
        "crude_note":        crude_note,
        "follow_up_sources": follow_up,
        "follow_up_trace":   follow_up_trace,
        "dropped_market_claims": dropped_market_claims,
        "unmatched_claims":  unmatched_claims,
        "extraction_coverage": extraction_coverage,
        "triage_summary":    triage_summary,
    }

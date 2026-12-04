"""RC11 compare regression tests (run-27/28/29/30 gap evidence).

Every test is built from the real run evidence in
~/workspace/goals/zaau-s-signal-sieve-daily-x-posts/hidden_files/
(2026-11-2[6789]-feeds + sieve-compare.json). Run as a script
(`python test_rc11_compare.py`) or under pytest.
"""
import unittest

from app import app as flask_app
from signal_compare import (
    _generic_is_version,
    compare_documents,
    extract_generic_quantitative_claims,
    extract_numeric_claims,
)


def _all_claims(text, name="doc"):
    base = extract_numeric_claims(text)
    return base + extract_generic_quantitative_claims(text, name, base)


def _docs(*texts):
    return [{"text": t, "source_name": f"doc_{i + 1}"} for i, t in enumerate(texts)]


class BFCLAndMode(unittest.TestCase):
    def test_bfcl_79_vs_73_conflicts(self):
        # Run 28: TechTimes' 79.55 vs the primary's 73.28 must conflict.
        # The primary also reports an Instant-mode 63.62 for the same
        # benchmark — the mode partition keeps it from blocking the
        # conflict ("one source reports several values").
        primary = (
            "FCL v4: 73.28, SWE-bench Verified: 80.89.\n"
            "Instant mode: FCL v4 63.62 vs 51.57, SWE-bench Verified 80.82 vs 39.70."
        )
        techtimes = (
            "It scores 79.55% on BFCL v4 against 73.12% for DeepSeek V4 Flash 0731, "
            "80.33% on IFBench against 75.67% for DeepSeek V4.1 Flash."
        )
        res = compare_documents(_docs(primary, techtimes))
        bfcl = [c for c in res["conflicts"] if c["entity_key"] == "bfcl"]
        self.assertEqual(len(bfcl), 1)
        self.assertEqual(sorted(v["value"] for v in bfcl[0]["values"]), [73.28, 79.55])

    def test_against_number_is_not_the_subjects_score(self):
        # Run 28: "79.55% on BFCL v4 against 73.12% for DeepSeek" —
        # the 73.12 is DeepSeek's figure, not a BFCL claim.
        claims = _all_claims(
            "It scores 79.55% on BFCL v4 against 73.12% for DeepSeek V4 Flash 0731.")
        self.assertFalse([c for c in claims
                          if c["entity_key"] == "bfcl" and c["numeric_value"] == 73.12])

    def test_swebench_8089_aligns_without_rivals(self):
        # Run 28: the flagship's 80.89 aligns across docs; the 37B
        # model's 70.80 and GLM-5.3's 86.67 partition apart by subject.
        # (The aligning form is the "% on <bench>" one Unite.AI and
        # alfw use; TechTimes' bare "posts 80.89 on SWE-bench
        # Verified" mints generic, not mapped.)
        primary = "SWE-bench Verified (7-hour timeout): 80.89, SWE-bench Multilingual: 77.00."
        unite = "It posts 80.89% on SWE-bench Verified in Reasoning mode."
        techtimes = (
            "The 708B model was extended in stages. "
            "The 37B model beats Qwen3.6-35B-A3B in reasoning mode on "
            "SWE-bench Verified (70.80% against 67.80%). "
            "The same table lists GLM-5.3 at 86.67."
        )
        res = compare_documents(_docs(primary, unite, techtimes))
        aligned = [a for a in res["alignment"] if a["entity_key"] == "swe-bench"
                   and 80.89 in [v["value"] for v in a["values"]]]
        self.assertEqual(len(aligned), 1)
        self.assertEqual(sorted(v["value"] for v in aligned[0]["values"]), [80.89, 80.89])
        self.assertFalse([c for c in res["conflicts"] if c["entity_key"] == "swe-bench"])
        self.assertFalse([a for a in res["alignment"] if a["entity_key"] == "swe-bench"
                          and 70.8 in [v["value"] for v in a["values"]]
                          and 80.89 in [v["value"] for v in a["values"]]])

    def test_swebench_junk_values_do_not_mint(self):
        # Run 28: "(7-hour timeout)" must not mint 7.0 and
        # "Terminal-Bench 2.0 and 2.1" must not mint 2.1 as SWE-bench.
        claims = _all_claims(
            "SWE-bench Verified (7-hour timeout): 80.89. "
            "Terminal-Bench 2.0 and 2.1 were also run.")
        junk = [c for c in claims if c["entity_key"] == "swe-bench"
                and c["numeric_value"] in (2.1, 7.0)]
        self.assertEqual(junk, [])

    def test_graphwalks_gain_is_not_a_graphwalks_score(self):
        # Run 28: "31.67 on HMMT ..., and 28.03 on GraphWalks" must
        # not attach GraphWalks to 31.67, and the AA-LCR 70.33 must
        # not bench to GraphWalks either — no GraphWalks conflict.
        doc1 = ("GigaChat 4 gained 41.12 percentage points on SWE-bench Verified, "
                "31.67 on HMMT (pass@8), and 28.03 on GraphWalks.")
        doc2 = "On long-context tests it posts 100.00 on NIH Complex, 74.92 on GraphWalks and 70.33 on AA-LCR."
        res = compare_documents(_docs(doc1, doc2))
        self.assertFalse([c for c in res["conflicts"]
                          if "graphwalks" in c["entity_key"].lower()])


class ContextWindow(unittest.TestCase):
    def test_1m_vs_262144_related_properties(self):
        # Run 30 / R30-01: the model card's 1M vs the config's
        # 262,144 are RELATED PROPERTIES, not a conflict — 1M is
        # the stated/supported maximum, 262,144 is the shipped
        # max_position_embeddings. The old test asserted exactly
        # the conflict Arch rejected (Swordthumb F1; Arch ruling
        # §1) — it is inverted here, red-before-green.
        card = "| Context window | 1M tokens |\n| Transformer layers | 63 |"
        router = ("The introduction promises a one-million-token context window. "
                  "The configuration file that ships with the weights sets "
                  "max_position_embeddings to 262,144.")
        res = compare_documents(_docs(card, router))
        self.assertFalse([c for c in res["conflicts"] if c["entity_key"] == "context-window"])
        clar = [c for c in res["needs_source_clarification"]
                if c["entity_key"] == "context-window"]
        self.assertEqual(len(clar), 1)
        self.assertEqual(clar[0].get("relation"), "related_properties")
        self.assertIn("supported maximum", clar[0]["note"])
        self.assertIn("shipped configuration", clar[0]["note"])

    def test_same_facet_context_windows_still_conflict(self):
        # Two STATED windows that disagree are a genuine conflict —
        # the related-properties diversion fires only when the
        # facets differ (configured vs stated).
        doc1 = "| Context window | 1M tokens |"
        doc2 = "| Context window | 2M tokens |"
        res = compare_documents(_docs(doc1, doc2))
        cw = [c for c in res["conflicts"] if c["entity_key"] == "context-window"]
        self.assertEqual(len(cw), 1)
        self.assertEqual(sorted(v["value"] for v in cw[0]["values"]), [1000000.0, 2000000.0])

    def test_vs_pair_is_skipped(self):
        # Run 28, Table 1: "Maximum context length 262,144 vs
        # 1,048,576" is ambiguous without the column mapping — no
        # context-window claim mints from it at all.
        claims = _all_claims(
            "Model specifications (Table 1). GigaChat 3.5 vs GigaChat 4: "
            "Maximum context length 262,144 vs 1,048,576.")
        self.assertFalse([c for c in claims if c["entity_key"] == "context-window"])

    def test_heading_does_not_mint(self):
        claims = _all_claims("## Where the 1M context claim gets fuzzy\nSome text.")
        self.assertFalse([c for c in claims if c["entity_key"] == "context-window"])


class PerTaskPricing(unittest.TestCase):
    TABLE_1 = ("Liquid AI d1.3-ultra, 76.4, US$133 per million tasks, 191 ms per task.\n"
               "Base Labs Bison 31B, 75.9, US$345, 154 ms.")
    TABLE_2 = ("d1.3-ultra (Liquid AI): Decision Index v2.1 76.4, $133 cost per 1M tasks, 191 ms time per task.\n"
               "Bison 31B (Baseten): 75.9 (76 rounded), $345, 154 ms.")

    def test_133_345_compare_not_abstain(self):
        # Run 29: the per-task prices must compare, not abstain.
        res = compare_documents(_docs(self.TABLE_1, self.TABLE_2))
        self.assertEqual(res["unmatched_claims"], [])
        per_task = [a for a in res["alignment"] if a["entity_key"] == "pricing-per-task"]
        self.assertEqual(sorted(v["value"] for a in per_task for v in a["values"]),
                         [133.0, 133.0, 345.0, 345.0])

    def test_same_price_different_models_do_not_merge(self):
        # Run 29: d1.2-ultra's $133 and d1.3-ultra's $133 are different
        # models' prices — they must not align as one claim.
        res = compare_documents(_docs(
            "Liquid AI d1.2-ultra, 74.8, US$133 per million tasks, 218 ms.",
            "Liquid AI d1.3-ultra, 76.4, US$133 per million tasks, 191 ms per task."))
        merged = [a for a in res["alignment"] if a["entity_key"] == "pricing-per-task"]
        self.assertEqual(merged, [])
        uniques = [u for u in res["unique_claims"] if u["entity_key"] == "pricing-per-task"]
        self.assertEqual(len(uniques), 2)


class GenericJunk(unittest.TestCase):
    def test_31b_is_not_a_task_count(self):
        # Run 29: "Bison 31B answers each task in 154 milliseconds"
        # must not mint 31,000,000,000 as a task count.
        claims = _all_claims("Bison 31B answers each task in 154 milliseconds.")
        self.assertFalse([c for c in claims if c["numeric_value"] == 31000000000.0])

    def test_temperature_is_not_a_parameter_size(self):
        # Run 30: "temperature=1.0, top_p=0.95, top_k=20" are sampling
        # settings, not measurements.
        claims = _all_claims(
            "sampling parameters (temperature=1.0, top_p=0.95, top_k=20).")
        self.assertFalse([c for c in claims
                          if c["numeric_value"] in (1.0, 0.95, 20.0)
                          and "param" in (c.get("entity_label") or "").lower()])

    def test_23_configurations_is_not_a_score(self):
        # Run 30: "23 model configurations" is a count of
        # configurations, not a score of 23.0.
        claims = _all_claims(
            "With an overall score of 45.064, it ranked fifth among the "
            "23 model configurations evaluated.")
        self.assertFalse([c for c in claims
                          if c["numeric_value"] == 23.0 and "|score|" in c["entity_key"]])

    def test_nomi_version_is_not_a_score(self):
        # Run 27: "NOMI Intelligence 4.0" is a version, not a 4.0 score.
        claims = _all_claims("NOMI Intelligence 4.0 reduces latency by 54%.")
        self.assertFalse([c for c in claims
                          if c["numeric_value"] == 4.0 and "nomi" in (c.get("entity_label") or "").lower()])

    def test_latency_mints_by_kind(self):
        # Run 27: chassis vs whole-vehicle latency are different kinds.
        # The vehicle group aligns across docs (per-doc modal: 54 and
        # 50 in one alignment, not a conflict — value-set logic); the
        # chassis group aligns separately.
        doc1 = ("reduces chassis control latency by 78% and overall vehicle "
                "control latency by 54%.")
        doc2 = ("chassis control latency down 78%, whole-vehicle latency "
                "down about 50%.")
        res = compare_documents(_docs(doc1, doc2))
        lat = [a for a in res["alignment"] if "latency" in a["entity_key"]]
        self.assertEqual(len(lat), 2)
        chassis = [a for a in lat if "lat=chassis" in a["entity_key"]]
        self.assertEqual(sorted(v["value"] for v in chassis[0]["values"]), [78.0, 78.0])
        self.assertFalse(res["conflicts"])

    def test_560_vs_572_both_surface(self):
        # Run 30: the card's 560B aligns; the sidebar's 572B surfaces
        # (OrcaRouter-only, so clarification, not a conflict).
        router = ("- Parameters — 560 billion total, 25 billion active per token. "
                  "The sidebar reports 572B, which counts the multi-token-prediction "
                  "head; the card's own figure is 560B.")
        card = "LingSante-3.1-flash has 560 billion total parameters."
        claims = _all_claims(router)
        self.assertTrue([c for c in claims if c["numeric_value"] == 572000000000.0
                         and "parameters" in c["entity_key"]])
        res = compare_documents(_docs(router, card))
        aligned = [a for a in res["alignment"]
                   if "parameters" in a["entity_key"]
                   and 560000000000.0 in [v["value"] for v in a["values"]]]
        self.assertEqual(len(aligned), 1)


class CrossDocKeys(unittest.TestCase):
    def test_deepseek_is_not_a_benchmark(self):
        # Run 28: scores on Instant TB 2.1 / DeepSWE must key by their
        # benchmark, never as a pooled "DeepSeek score" conflict.
        doc1 = "DeepSeek V4 Flash scores 70.77% on Instant TB 2.1."
        doc2 = "DeepSeek V4 Flash scores 74.34% on DeepSWE."
        res = compare_documents(_docs(doc1, doc2))
        self.assertFalse([c for c in res["conflicts"] if "deepseek" in c["entity_key"].lower()])
        claims = _all_claims(doc1 + " " + doc2)
        self.assertFalse([c for c in claims if "bench=deepseek" in c["entity_key"]])

    def test_healthbench_aligns_and_hle_with_tools_keys(self):
        # Run 30: OrcaRouter's 65.72 (via the "figure" cue) aligns
        # with AI Weekly's; 72.22 keys to HLE-with-tools, not BrowseComp.
        weekly = ("claims 65.72 on HealthBench Professional, 72.22 on HLE-with-tools, "
                  "and 94.10 on BrowseComp.")
        router = "- HealthBench Professional — 65.72, the highest figure in that row."
        res = compare_documents(_docs(weekly, router))
        hb = [a for a in res["alignment"]
              if "healthbench" in a["entity_key"] and 65.72 in [v["value"] for v in a["values"]]]
        self.assertEqual(len(hb), 1)
        claims = _all_claims(weekly)
        self.assertTrue([c for c in claims if c["numeric_value"] == 72.22
                         and "bench=hle-with-tools" in c["entity_key"]])

    def test_decision_index_keys_not_conflicts(self):
        # Run 29: 76.4 and 75.9 share bench=decision-index and are
        # within tolerance — no conflict; 76.4 aligns across docs.
        doc1 = "d1.3-ultra scores 76.4 on the Decision Index."
        doc2 = "d1.3-ultra scores 76.4 on the Decision Index; Bison 31B 75.9."
        res = compare_documents(_docs(doc1, doc2))
        self.assertFalse([c for c in res["conflicts"] if "decision" in c["entity_key"].lower()])
        di = [a for a in res["alignment"]
              if "decision-index" in a["entity_key"]
              and 76.4 in [v["value"] for v in a["values"]]]
        self.assertEqual(len(di), 1)


class BothModelsAnaphora(unittest.TestCase):
    def test_both_models_scored_mints_two_claims(self):
        # Run 29 / R29-01 (Arch Decision 2B): one occurrence
        # ("Both models scored 76.4") supports TWO claims, one
        # per model named before it.
        doc = ("Liquid AI d1.3-ultra and Baseten Bison 31B top the Decision Index. "
               "Both models scored 76.4 on the Decision Index.")
        claims = _all_claims(doc)
        di = [c for c in claims
              if "decision-index" in c["entity_key"]
              and c["numeric_value"] == 76.4]
        self.assertEqual(len(di), 2)
        self.assertEqual({c["subject"] for c in di}, {"d1-3-ultra", "bison-31b"})

    def test_both_models_without_two_antecedents_stays_unstated(self):
        # No two named antecedents: the claim still mints once,
        # unstated — the split never guesses.
        claims = _all_claims("Both models scored 76.4 on the Decision Index.")
        di = [c for c in claims
              if "decision-index" in c["entity_key"]
              and c["numeric_value"] == 76.4]
        self.assertEqual(len(di), 1)
        self.assertEqual(di[0]["subject"], "")

    def test_both_models_real_briefing_shape_splits_subjects(self):
        # The REAL Crypto Briefing sentence (R29-01) puts the
        # benchmark in the previous sentence — "Both models scored
        # 76.4." on its own. The split still fires: two claims,
        # one per antecedent model. The benchmark does NOT carry
        # across sentences (sentence-scoped resolution), so these
        # claims are bench-less — pinned here so that limitation
        # stays visible instead of silently changing.
        doc = ("Liquid AI has released d1.3-ultra, which ties Bison 31B for first place "
               "on the Artificial Analysis Decision Index v2.1. Both models scored 76.4.")
        claims = _all_claims(doc)
        both = [c for c in claims if c["numeric_value"] == 76.4
                and c.get("span", "") == "Both models scored 76.4."]
        self.assertEqual(len(both), 2)
        self.assertEqual({c["subject"] for c in both}, {"d1-3-ultra", "bison-31b"})

    def test_bison_76_vs_75_rounding_facet(self):
        # R29-01: Crypto Briefing's "both scored 76.4" (Bison's
        # 76.4) against Chain's 75.9 — no conflict, and the
        # alignment carries the rounding facet: both display 76.
        briefing = ("Liquid AI d1.3-ultra and Baseten Bison 31B top the Decision Index. "
                    "Both models scored 76.4 on the Decision Index.")
        chain = "Bison 31B scores 75.9 on the Decision Index."
        res = compare_documents(_docs(briefing, chain))
        self.assertFalse([c for c in res["conflicts"]
                          if "decision" in c["entity_key"].lower()])
        bison = [a for a in res["alignment"]
                 if "decision-index" in a["entity_key"]
                 and {v["value"] for v in a["values"]} == {75.9, 76.4}]
        self.assertEqual(len(bison), 1)
        self.assertIn("76", bison[0].get("rounding_note", ""))


class TestGridMinting(unittest.TestCase):
    # Real R28 feed text (frozen 2026-11-27 primary-tech-report.txt):
    # Table 7's header names 7 columns; each row carries 7 values.
    # R28-07: the cells ARE attributable from the frozen text.
    HEADER = ("Reasoning results (Table 7, code and general). Columns: GigaChat 4 708B, "
              "GigaChat 3.5 Ultra 432B, DeepSeek V4 Flash 0731, GLM-5.3, DeepSeek 4.1 1017, "
              "Qwen 3.5 397B, Mistral 4 Large.")
    TABLE_7 = (
        "LiveCodeBench v6: 88.82, 85.40, 90.00, 82.67, 90.14, 86.64, 84.64.\n"
        "SWE-bench Verified (7-hour timeout): 80.89, 64.70, 81.80, 86.67, 79.40, 73.00, 79.60.\n"
        "SWE-bench Multilingual (7-hour timeout): 77.00, no score, 73.00, 80.33, 79.33, 66.33, 81.67.\n"
        "DeepSWE (7-hour timeout): 35.40, no score, 53.10, 67.26, 74.34, 3.54, 61.95.\n"
        "Terminal-Bench 2.0 (7-hour timeout): 71.26, 30.30, 55.01, 71.67, 61.80, 56.18, 77.78.\n"
    )
    TABLE_8 = (
        "Reasoning results (Table 8, STEM and agentic). Same column order.\n"
        "GPQA Diamond: 82.83, 82.30, 91.00, 90.40, 90.91, 85.35, 87.37.\n"
        "FCL v4: 73.28, 58.59, 73.12, 68.29, 72.18, 69.10, 70.68.\n"
    )

    def _claims(self):
        return _all_claims(self.HEADER + "\n" + self.TABLE_7 + "\n" + self.TABLE_8)

    def test_mapped_cells_mint_with_column_subject(self):
        # FCL v4 (mapped: bfcl) and SWE-bench Verified (mapped:
        # swe-bench) mint with their column model's subject.
        claims = self._claims()
        fcl = [c for c in claims if c["entity_key"] == "bfcl"
               and c["numeric_value"] == 73.28]
        self.assertEqual([(c["subject"]) for c in fcl], ["gigachat-4-708b"])
        swe = [c for c in claims if c["entity_key"] == "swe-bench"
               and c["numeric_value"] == 80.89]
        self.assertEqual([(c["subject"]) for c in swe], ["gigachat-4-708b"])
        second = [c for c in claims if c["entity_key"] == "swe-bench"
                  and c["numeric_value"] == 64.70]
        self.assertEqual([(c["subject"]) for c in second],
                         ["gigachat-3-5-ultra-432b"])
        third = [c for c in claims if c["entity_key"] == "bfcl"
                 and c["numeric_value"] == 73.12]
        self.assertEqual([(c["subject"]) for c in third],
                         ["deepseek-v4-flash-0731"])
        last = [c for c in claims if c["entity_key"] == "bfcl"
                and c["numeric_value"] == 70.68]
        self.assertEqual([(c["subject"]) for c in last], ["mistral-4-large"])

    def test_unmapped_cells_mint_with_column_subject(self):
        # DeepSWE and LiveCodeBench are unmapped: they mint as
        # generic bench claims, still with the column subject.
        claims = self._claims()
        ds = [c for c in claims if "bench=deepswe" in c["entity_key"]
              and c["numeric_value"] == 35.40]
        self.assertEqual([(c["subject"]) for c in ds], ["gigachat-4-708b"])
        lc = [c for c in claims if "bench=livecodebench" in c["entity_key"]
              and c["numeric_value"] == 88.82]
        self.assertEqual([(c["subject"]) for c in lc], ["gigachat-4-708b"])

    def test_no_score_cells_mint_nothing(self):
        # The Multilingual row's second cell is "no score": the
        # row yields 6 claims, not 7, and no claim carries the
        # second column's subject for that row.
        claims = self._claims()
        multi = [c for c in claims
                 if "SWE-bench Multilingual" in (c.get("context", "") or c.get("span", ""))]
        self.assertEqual(len(multi), 6)
        self.assertFalse([c for c in multi
                          if c["subject"] == "gigachat-3-5-ultra-432b"])


class ChunkedCompare(unittest.TestCase):
    def setUp(self):
        self.client = flask_app.test_client()

    def _long_doc(self, chars):
        para = ("GigaChat 4 scores 80.89% on SWE-bench Verified and 73.28% on BFCL v4. "
                "The 708B model was extended in stages to a 1M-token context window.\n")
        text = ""
        while len(text) < chars:
            text += para
        return text[:chars]

    def test_over_long_doc_chunks_instead_of_413(self):
        # Run-27 gap A5: a 14,147-char document compares in chunks.
        r = self.client.post("/api/v1/compare", json={"documents": [
            {"text": self._long_doc(14147), "source_name": "long"},
            {"text": "GigaChat 4 scores 79.55% on BFCL v4.", "source_name": "short"}]})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(len(body["chunked_documents"]), 1)
        self.assertEqual(body["chunked_documents"][0]["original_chars"], 14147)
        self.assertEqual(body["chunked_documents"][0]["chars_compared"], 14147)
        self.assertGreaterEqual(body["chunked_documents"][0]["chunks"], 2)

    def test_over_absolute_ceiling_still_413s(self):
        r = self.client.post("/api/v1/compare", json={"documents": [
            {"text": self._long_doc(50001), "source_name": "huge"},
            {"text": "short", "source_name": "short"}]})
        self.assertEqual(r.status_code, 413)
        self.assertEqual(r.get_json()["error"], "text_too_long")

    def test_analyze_cap_unchanged(self):
        r = self.client.post("/api/v1/analyze", json={"text": self._long_doc(14147)})
        self.assertEqual(r.status_code, 413)
        self.assertEqual(r.get_json()["error"], "text_too_long")


class RC11Maintenance(unittest.TestCase):
    """RC11 maintenance track, Dec 3, 2026 — live R31–R34 gap guards.

    Every fixture is freshly invented (invented model and benchmark
    names), never the frozen corpora or the R27–R30 feeds.
    """

    def test_bare_integer_version_after_unknown_model_name(self):
        # R32 gap 10: "Nemotron 4" minted 4.0 claims (agents / tokens /
        # score / features) in the live pass — the closed model-token
        # list cannot know every new family, so the shape decides: a
        # bare integer directly after a capitalized name token is the
        # name's version, not a value.
        claims = _all_claims(
            "The centerpiece of the announcement is Zorblax 4, led by "
            "Zorblax 4 Super, designed to run complex agents while "
            "reducing the load per GPU.")
        self.assertFalse([c for c in claims if c["numeric_value"] == 4.0],
                         f"Zorblax 4 must not mint 4.0, got {claims}")
        claims = _all_claims("Quix 2, a family of open web agents, scores well.")
        self.assertFalse([c for c in claims if c["numeric_value"] == 2.0])

    def test_bare_integer_version_guard_keeps_real_counts(self):
        # The guard is shape-only: a count after a function word, a
        # month, or an ordinal still mints — and a versioned name
        # never swallows the sentence's real score.
        claims = _all_claims("The 4 models were tested on WebVoyager.")
        self.assertTrue([c for c in claims if c["numeric_value"] == 4.0])
        claims = _all_claims("First 4 models were tested on WebVoyager.")
        self.assertTrue([c for c in claims if c["numeric_value"] == 4.0])
        claims = _all_claims("Zorblax 4 scored 82.5% on WebVoyager.")
        self.assertFalse([c for c in claims if c["numeric_value"] == 4.0])
        self.assertTrue([c for c in claims
                         if c["numeric_value"] == 82.5
                         and "bench=webvoyager" in c["entity_key"]])

    def test_version_guard_lets_capitalized_verb_and_unit_mint(self):
        # Repair (Dec 4, 2026 — R34 "Lists 80" defect): the bare-integer
        # version guard ate a correctly-minted size claim because the
        # preceding token "Lists" is a capitalized verb, not a
        # versioned name. A capitalized reporting/counting verb is
        # not a name, and a bare integer directly followed by a
        # measurement unit is a measurement, not a version.
        # The exact R34 sentence mints the 80.0 size claim again.
        claims = _all_claims(
            "27B Card Lists 80 GB GPU Memory, Tested on Two H100s; "
            "4B Fits 16 to 24 GB")
        self.assertTrue([c for c in claims if c["numeric_value"] == 80.0],
                        f"Lists 80 GB must still mint 80.0, got {claims}")
        # "Lists 4 benchmarks" — the guard itself must not flag the
        # 4 as a version (asserted at guard level, since a bare
        # count with no metric cue does not mint at all — pre-existing
        # behaviour, same as "First 4 models shipped in March");
        # with a cue it mints as a real count.
        _s = "Lists 4 benchmarks"
        self.assertFalse(_generic_is_version(_s, _s.index("4"), _s.index("4") + 1))
        claims = _all_claims("Lists 4 benchmarks on WebVoyager.")
        self.assertTrue([c for c in claims if c["numeric_value"] == 4.0],
                        f"Lists 4 benchmarks must mint 4.0, got {claims}")
        # Same shape, other listed verbs.
        _s = "Scores 4 out of 5"
        self.assertFalse(_generic_is_version(_s, _s.index("4"), _s.index("4") + 1))
        # The repair must not unblock real versions: a name token
        # before the integer still blocks, and a unit after a name
        # does not rescue it ("Zorblax 4" is followed by a verb,
        # not a unit — see test_bare_integer_version_after_unknown_model_name).
        _s = "Zorblax 4 scored 82.5% on WebVoyager."
        self.assertTrue(_generic_is_version(_s, _s.index("4"), _s.index("4") + 1))

    def test_numbered_thing_noun_still_mints(self):
        # Regression (Nov 9 packet): "Figure 3 alt text gives mean
        # rewards" mints a 3.0 claim the suites pin — "Figure 3"
        # names the third figure, not a versioned product, so the
        # bare-integer guard must not eat it. Same for the
        # abbreviated form "Fig. 3".
        claims = _all_claims("Figure 3 shows the results on WebVoyager.")
        self.assertTrue([c for c in claims if c["numeric_value"] == 3.0],
                        f"Figure 3 must still mint 3.0, got {claims}")
        claims = _all_claims("Fig. 3 shows the results on WebVoyager.")
        self.assertTrue([c for c in claims if c["numeric_value"] == 3.0],
                        f"Fig. 3 must still mint 3.0, got {claims}")
        claims = _all_claims("Step 3 of the pipeline runs on WebVoyager.")
        self.assertTrue([c for c in claims if c["numeric_value"] == 3.0])

    def test_magnitude_size_descriptor_is_not_a_count(self):
        # R34: "27B dense models" minted 27,000,000,000 models and
        # "a 4B agent" minted 4,000,000,000 agents. A magnitude letter
        # before a sized object names the size, not a count of billions.
        claims = _all_claims(
            "Size: 4B, 9B and 27B dense models, fine-tuned from a base model.")
        self.assertFalse([c for c in claims
                          if c["numeric_value"] in (4000000000.0, 9000000000.0, 27000000000.0)],
                         f"size descriptors must not mint counts, got {claims}")
        claims = _all_claims(
            "ZorblaxRL reports 67.0% on Loom2Web for a 4B agent.")
        self.assertFalse([c for c in claims if c["numeric_value"] == 4000000000.0])
        self.assertTrue([c for c in claims if c["numeric_value"] == 67.0])

    def test_magnitude_positive_counts_still_mint(self):
        # B2 controls (Arch ruling §2, Dec 4, 2026): the narrowed
        # guard suppresses size descriptors but must NOT lose
        # genuine counts — "served 4B agents" and "evaluated 2M
        # models" mint exactly as pristine RC11 mints them.
        # (Note: 2M is two million, 2,000,000.0 — not 2e9.)
        claims = _all_claims("The platform served 4B agents.")
        self.assertTrue([c for c in claims
                         if c["numeric_value"] == 4000000000.0
                         and "agents" in c["entity_key"]],
                        f"served 4B agents must still mint 4e9, got {claims}")
        claims = _all_claims("Researchers evaluated 2M models.")
        self.assertTrue([c for c in claims
                         if c["numeric_value"] == 2000000.0
                         and "models" in c["entity_key"]],
                        f"evaluated 2M models must still mint 2e6, got {claims}")
        # And the size descriptor still does not mint.
        claims = _all_claims("A 4B agent completed the task.")
        self.assertFalse([c for c in claims
                          if c["numeric_value"] == 4000000000.0],
                         f"a 4B agent must not mint a count, got {claims}")

    def test_magnitude_count_nouns_still_mint(self):
        # The removal is narrow: countable units after a magnitude
        # letter still mint ("2B parameters", "420M tokens").
        claims = _all_claims("The model has 2B parameters.")
        self.assertTrue([c for c in claims
                         if c["numeric_value"] == 2000000000.0
                         and "parameters" in c["entity_key"]])
        claims = _all_claims("420M tokens were processed.")
        self.assertTrue([c for c in claims
                         if c["numeric_value"] == 420000000.0
                         and "tokens" in c["entity_key"]])

    def test_unknown_benchmark_in_own_phrase_stays_benchless(self):
        # R34 gap 3: "94.2% on WebVoyager and 75.3% on
        # Online-Mind2Web" labelled the 75.3 WebVoyager — the
        # number's own phrase names an unknown benchmark, so the
        # claim stays bench-less instead of taking the nearest
        # familiar label. (Loom2Web is invented: hyphen-free but
        # digit-interrupted, so it matches neither the CamelCase
        # pattern nor the phrase list — the same shape as the live
        # unknown name.)
        claims = _all_claims(
            "The 27B model hits 94.2% on WebVoyager and 75.3% on Loom2Web.")
        hit_942 = [c for c in claims if c["numeric_value"] == 94.2]
        self.assertTrue(hit_942)
        self.assertTrue(all("bench=webvoyager" in c["entity_key"] for c in hit_942))
        hit_753 = [c for c in claims if c["numeric_value"] == 75.3]
        self.assertTrue(hit_753)
        self.assertTrue(all("bench=" not in c["entity_key"] for c in hit_753),
                        f"75.3 must stay bench-less, got {hit_753}")

    def test_unknown_benchmark_guard_keeps_known_attachments(self):
        # The guard is own-phrase-only: a known benchmark still
        # attaches, a known bench before the number still attaches
        # when the number has no own-phrase benchmark, and "for
        # <owner>" never blocks the nearest-before fallback.
        claims = _all_claims("The model hits 94.2% on WebVoyager.")
        self.assertTrue([c for c in claims
                         if c["numeric_value"] == 94.2
                         and "bench=webvoyager" in c["entity_key"]])
        claims = _all_claims("On WebVoyager, the model scored 82.0%.")
        self.assertTrue([c for c in claims
                         if c["numeric_value"] == 82.0
                         and "bench=webvoyager" in c["entity_key"]])
        claims = _all_claims("DeepSWE 74.2% and 31.5% for Zorblax.")
        self.assertTrue([c for c in claims
                         if c["numeric_value"] == 31.5
                         and "bench=deepswe" in c["entity_key"]],
                        f"for <owner> must not block DeepSWE, got {claims}")


if __name__ == "__main__":
    unittest.main()

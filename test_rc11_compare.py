"""RC11 compare regression tests (run-27/28/29/30 gap evidence).

Every test is built from the real run evidence in
~/workspace/goals/zaau-s-signal-sieve-daily-x-posts/hidden_files/
(2026-11-2[6789]-feeds + sieve-compare.json). Run as a script
(`python test_rc11_compare.py`) or under pytest.
"""
import unittest

from app import app as flask_app
from signal_compare import (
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
    def test_1m_vs_262144_conflicts(self):
        # Run 30: the model card's 1M vs the config's 262,144.
        card = "| Context window | 1M tokens |\n| Transformer layers | 63 |"
        router = ("The introduction promises a one-million-token context window. "
                  "The configuration file that ships with the weights sets "
                  "max_position_embeddings to 262,144.")
        res = compare_documents(_docs(card, router))
        cw = [c for c in res["conflicts"] if c["entity_key"] == "context-window"]
        self.assertEqual(len(cw), 1)
        self.assertEqual(sorted(v["value"] for v in cw[0]["values"]), [262144.0, 1000000.0])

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


if __name__ == "__main__":
    unittest.main()

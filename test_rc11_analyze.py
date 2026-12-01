"""RC11 Analyze-workstream regression tests.

Built from the real run-27..30 evidence (2026-11-27..29 feeds). Each
test names the gap it pins; the comments cite the feed that produced
it. Runnable as a script (`python test_rc11_analyze.py`) and under
pytest.
"""
import unittest

from signal_extract import _is_key_signal_generic, _is_table_grid_row, detect_genre
from signal_sieve import (
    _extract_claimed_org,
    _feed_declared_org,
    _is_table_list_line,
    analyze,
    assess_x_news_post,
)


# --- C1: publisher-org parsing -------------------------------------------

class TestOrgParsing(unittest.TestCase):
    def test_parenthetical_name_qbitai(self):
        # run-27 Today for AI: "Today for AI (QbitAI) — ..." -> qbitai
        self.assertEqual(
            _feed_declared_org("Today for AI (QbitAI) — NIO Unveils World Model 3.0"),
            "qbitai")

    def test_handle_parenthetical_liquid(self):
        # run-29 X post: "Liquid AI (@liquidai) — ..." -> liquid ai (the
        # handle is NOT the org; the display name is)
        self.assertEqual(
            _feed_declared_org("Liquid AI (@liquidai) — X announcement post, d1.3-ultra (Nov 27, 2026)"),
            "liquid ai")

    def test_multiword_org_team(self):
        # run-28 primary: "Sber GigaChat team — ..."
        self.assertEqual(
            _feed_declared_org("Sber GigaChat team — GigaChat 4: Technical Report (Nov 26, 2026)"),
            "sber gigachat team")

    def test_camelcase_token(self):
        # run-30 model card: "inclusionAI — ..."
        self.assertEqual(
            _feed_declared_org("inclusionAI — LingSante-3.1-flash Hugging Face model card"),
            "inclusionai")

    def test_dotted_domain_org(self):
        self.assertEqual(
            _feed_declared_org("alfw.ai — GigaChat 4: MIT Flagship, Noncommercial Small Model"),
            "alfw.ai")
        self.assertEqual(_feed_declared_org("Unite.AI — GigaChat 4 debuts"), "unite.ai")

    def test_ampersand_org(self):
        # run-29 Sulat: "Sulat AI & Tech News — ..."
        self.assertEqual(
            _feed_declared_org("Sulat AI & Tech News — Liquid AI releases d1.3-ultra decision model (Nov 28, 2026)"),
            "sulat ai & tech news")


# --- C2: feed artifacts must never feed org inference --------------------

class TestFeedArtifacts(unittest.TestCase):
    def test_published_line_never_mints_published(self):
        # run-30 model card: "Published: repository created ...;
        # family announcement ..." used to mint org 'published'.
        text = (
            "# inclusionAI/LingSante-3.1-flash\n\n"
            "Published: repository created 2026-11-19; family announcement 2026-11-23\n\n"
            "LingSante-3.1-flash is a medical model built on Ling-3.1-flash.\n"
        )
        self.assertEqual(_extract_claimed_org(text), "inclusionai")

    def test_report_header_line_never_mints_report(self):
        # run-28 primary: pattern "X Team" used to match ACROSS the
        # line break ("Report\\nSber GigaChat team") and mint 'report'.
        text = (
            "Report\nSber GigaChat team\n\n"
            "We present GigaChat 4, a hybrid mixture-of-experts language model.\n"
        )
        self.assertEqual(_extract_claimed_org(text), "sber")


# --- D1: self-quotation must not fire the reporting-verb guardrail ------

NIO_TEXT = (
    "NIO Showcases Its AI Ambitions at 12th Anniversary Tech Day\n\n"
    "Marking its 12th anniversary, NIO unveiled its next-generation AI platform. "
    "According to Li, automobiles will become intelligent agents that understand their owners. "
    "William Li, Founder, Chairman, and CEO of NIO, said the company will invest heavily in AI research.\n"
)

TECH_REPORT_TEXT = (
    "We present GigaChat 4, a hybrid mixture-of-experts language model. "
    "We adapted the public runners for FCL v4 and tau2-Bench. "
    "We also implemented our own evaluators for LiveCodeBench v6. "
    "It also achieved the highest reported scores on several benchmarks, "
    "including IFBench and CoworkBench.\n"
)


class TestSelfQuotation(unittest.TestCase):
    def test_primary_quoting_own_ceo_keeps_primary(self):
        # run-27: "According to Li" quotes NIO's own CEO (named
        # in-text as Founder/Chairman/CEO of NIO) — not third-party
        # attribution.
        r = analyze(NIO_TEXT, source_type="primary", source_name="NIO",
                    source_url="https://www.nio.com/news/20261125001")
        self.assertEqual(r["source_type"], "primary")
        self.assertEqual(r["source_type_confidence"], 0.9)
        self.assertFalse(any("conflicts with genre" in f for f in r["flags"]))

    def test_adjectival_reported_does_not_veto(self):
        # run-28: "highest reported scores" is adjectival, not the
        # reporting verb "X reported ...".
        r = analyze(TECH_REPORT_TEXT, source_type="primary",
                    source_name="Sber GigaChat team",
                    source_url="https://giga.chat/blog/gigachat-4-tekhnicheskij-otchet")
        self.assertEqual(r["source_type"], "primary")
        self.assertEqual(r["source_type_confidence"], 0.9)
        self.assertFalse(any("conflicts with genre" in f for f in r["flags"]))


# --- D2: table blocks must not tank coherence -----------------------------

TABLE_HEAVY_TEXT = (
    "GigaChat 4 is Sber's new open-weight model family. "
    "The technical report lists its scores across seven benchmarks, and the table is the evidence.\n"
    "LiveCodeBench v6: 88.82, 85.40, 90.00, 82.67, 90.14, 86.64, 84.64.\n"
    "SWE-bench Verified (7-hour timeout): 80.89, 64.70, 81.80, 86.67, 79.40, 73.00, 79.60.\n"
    "SWE-bench Multilingual (7-hour timeout): 77.00, no score, 73.00, 80.33, 79.33, 66.33, 81.67.\n"
    "DeepSWE (7-hour timeout): 35.40, no score, 53.10, 67.26, 74.34, 3.54, 61.95.\n"
    "NL2Repo (7-hour timeout): 30.89, 5.00, 33.13, 28.69, 5.90, 18.59, 27.88.\n"
    "Terminal-Bench 2.0 (7-hour timeout): 71.26, 30.30, 55.01, 71.67, 61.80, 56.18, 77.78.\n"
    "The report shows a large improvement over its predecessor and named rivals ahead of it "
    "on the headline coding rows, and the compact model's scores rest on its card.\n"
)


class TestTableCoherence(unittest.TestCase):
    def test_grid_rows_are_table_lines(self):
        # run-28 primary grid rows carry no pipes or bullets.
        self.assertTrue(_is_table_list_line(
            "LiveCodeBench v6: 88.82, 85.40, 90.00, 82.67, 90.14, 86.64, 84.64."))
        # run-29 Chain price rows carry $ amounts and rounded values.
        self.assertTrue(_is_table_list_line(
            "Bison 31B (Baseten): 75.9 (76 rounded), $345, 154 ms."))
        self.assertTrue(_is_table_list_line(
            "d1.3-ultra (Liquid AI): Decision Index v2.1 76.4, $133 cost per 1M tasks, 191 ms time per task."))
        # A prose sentence with a few numbers and no colon stays prose.
        self.assertFalse(_is_table_list_line(
            "the scores were 80, 90, and 70 in three runs"))

    def test_table_heavy_doc_has_no_low_coherence_flag(self):
        r = analyze(TABLE_HEAVY_TEXT, source_type="secondary",
                    source_name="Sber GigaChat team",
                    source_url="https://giga.chat/blog/gigachat-4-tekhnicheskij-otchet")
        self.assertFalse(any("Low internal coherence" in f for f in r["flags"]))


# --- D3: a dated feed header satisfies the X timestamp --------------------

X_POST_TEXT = (
    "Liquid AI (@liquidai) — X announcement post, November 27, 2026\n\n"
    "Today we release d1.3-ultra, our most powerful decision model, "
    "recursively improved from d1-ultra.\n"
    "#1 on @ArtificialAnlys decision index 2.1. (76.4)\n\n"
    "Better decisions overall: improvements across our internal suite of 100+ benchmarks.\n"
)


class TestXPostTimestamp(unittest.TestCase):
    def test_month_name_header_date_counts(self):
        # run-29: the header carries "November 27, 2026" — that is a
        # receipt date even though no ISO date or clock time appears.
        self.assertTrue(assess_x_news_post(X_POST_TEXT)["has_timestamp"])

    def test_no_lacks_timestamp_flag(self):
        r = analyze(X_POST_TEXT, source_type="primary",
                    source_name="Liquid AI (@liquidai)",
                    source_url="https://x.com/liquidai/status/1999999999999999999")
        self.assertFalse(any("lacks a clear timestamp" in f for f in r["flags"]))


# --- E1: genre honesty -----------------------------------------------------

class TestGenre(unittest.TestCase):
    def test_hf_model_card_is_release_artifact(self):
        # run-30: the LingSante card is a release artefact, not a
        # generic article.
        card = (
            "# inclusionAI/LingSante-3.1-flash\n\n"
            "LingSante-3.1-flash is a 560-billion-parameter medical model. "
            "Total parameters: 560B. Activated parameters per token: 25B.\n"
        )
        self.assertEqual(
            detect_genre(card, "https://huggingface.co/inclusionAI/LingSante-3.1-flash"),
            "release_artifact")

    def test_opinion_marker_beats_press_release_mention(self):
        # run-27 Frontier Now: the piece DISCUSSES a press release
        # and carries "Our take" — it is not itself a release.
        text = (
            "Frontier Now — NIO's AI day\n\n"
            "NIO's press release describes a new AI platform. "
            "The press release is long on vision and short on dates. "
            "Our take: the platform matters more than the press release framing.\n"
        )
        self.assertNotEqual(detect_genre(text, ""), "official_release")

    def test_index_heavy_text_is_not_market_snapshot(self):
        # run-29 Sulat: "index" x-many plus "options" alone must not
        # pass the snapshot gate — a benchmark index is not a market.
        text = (
            "Artificial Analysis, the benchmarking firm that runs the Decision Index, "
            "scores it 76.4, first among 27 models on the index. "
            "That is half a point ahead of Baseten's Bison 31B at 75.9 on the same index. "
            "The index weighs six evaluations. Options for buyers include the Liquid "
            "console and Baseten, and the index is the measure that matters.\n"
        )
        self.assertNotEqual(detect_genre(text, ""), "financial_market_snapshot")

    def test_quoted_vendor_voice_is_not_announcement(self):
        # run-29 Chain: the vendor's "Today we release ..." sits
        # inside quotes in a secondary article — the article does
        # not inherit the vendor's announcement voice.
        text = (
            "Chain AI Wire. Published 2026-11-28.\n\n"
            "Liquid AI has released d1.3-ultra, the newest model in its d1 family of decision models. "
            "Liquid announced the model in a post on X, calling it the most powerful decision model it has shipped. "
            "\"Today we release d1.3-ultra, our most powerful decision model, recursively improved from d1-ultra.\" "
            "The Decision Index v2.1 scores each model on six evaluations, and the index table shows d1.3-ultra at 76.4. "
            "Options for buyers include the Liquid console.\n"
        )
        self.assertEqual(detect_genre(text, ""), "generic_article")
        r = analyze(text, source_type="secondary", source_name="Chain AI Wire",
                    source_url="https://chainaiwire.example/liquid")
        self.assertNotEqual(r["source_genre"], "official_release")


# --- F1: high-confidence inferred "unknown" is a flagged contradiction ---

PLAIN_SECONDARY_TEXT = (
    "GigaChat 4 is Sber's new open-weight model family, with a 708-billion-parameter flagship "
    "and a 37-billion-parameter version. Both carry a maximum context of 1,048,576 tokens. "
    "The flagship posts 80.89 on SWE-bench Verified in Reasoning mode, while the same table "
    "lists GLM-5.3 at 86.67. Its Humanity's Last Exam score, text only, is 23.91.\n"
)


class TestUnknownInference(unittest.TestCase):
    def test_unknown_inference_flagged_but_declared_stands(self):
        # run-28 alfw / run-29 Chain / run-30 Science Times: declared
        # secondary, inferred 'unknown' at 0.90 — flagged, not
        # silently accepted, and the declared type still stands.
        r = analyze(PLAIN_SECONDARY_TEXT, source_type="secondary",
                    source_name="alfw.ai", source_url="https://alfw.ai/gigachat-4")
        self.assertEqual(r["source_type"], "secondary")
        self.assertEqual(r["inferred_source_type"], "unknown")
        self.assertEqual(r["source_type_confidence"], 0.9)
        self.assertTrue(any("inferred 'unknown'" in f for f in r["flags"]))

    def test_unknown_inference_does_not_flag_declared_primary(self):
        # Cognition-anchor guard: a declared primary with inferred
        # 'unknown' must NOT pick up the F1 flag (that would break
        # the pinned primary-with-no-flags fixture).
        r = analyze(NIO_TEXT, source_type="primary", source_name="NIO",
                    source_url="https://www.nio.com/news/20261125001")
        self.assertFalse(any("inferred 'unknown'" in f for f in r["flags"]))


# --- F2: opinion is genre, not a custody contradiction --------------------

OPINION_SECONDARY_TEXT = (
    "I think the model card is the real story here. The sidebar figure is the one "
    "to trust, and the card's own numbers are the receipt. The launch is unannounced and the "
    "evidence is thin, but the artefact itself is what matters for buyers. "
    "The price table is the part I keep coming back to, because it shows what the score "
    "actually costs to run, and that is the question a buyer should ask first.\n"
)


class TestOpinionNoDiscount(unittest.TestCase):
    def test_opinion_does_not_discount_secondary(self):
        # run-30 OrcaRouter: inferred 'opinion' vs declared
        # 'secondary' used to cap confidence at 0.40 with a custody
        # warning. Opinion is a stance, not a contradiction.
        r = analyze(OPINION_SECONDARY_TEXT, source_type="secondary",
                    source_name="OrcaRouter",
                    source_url="https://orcarouter.example/lingsante")
        self.assertEqual(r["source_type"], "secondary")
        self.assertEqual(r["inferred_source_type"], "opinion")
        self.assertEqual(r["source_type_confidence"], 0.9)
        self.assertFalse(any("contradiction" in f.lower() for f in r["flags"]))
        # Pre-fix this came back as a custody 'mismatch' warning with
        # confidence capped at 0.40. 'watch' here is mid custody from
        # the synthetic's low attribution density, not a mismatch.
        self.assertNotEqual(r["custody_warning_level"], "mismatch")


# --- B1: numbers mint from table cells and quoted spans -------------------

class TestKeySignalRecall(unittest.TestCase):
    def test_table_grid_row_mints(self):
        self.assertTrue(_is_key_signal_generic(
            "LiveCodeBench v6: 88.82, 85.40, 90.00, 82.67, 90.14, 86.64, 84.64."))
        # run-29 Sulat sub-test row: the sentence-final value carries
        # its period ("66.3 vs 60.1.") and must still count.
        self.assertTrue(_is_table_grid_row(
            "AA-Omniscience-Decision (15%): 66.3 vs 60.1."))
        self.assertTrue(_is_key_signal_generic(
            "AA-Omniscience-Decision (15%): 66.3 vs 60.1."))

    def test_bare_decimal_with_metric_cue_mints(self):
        # run-29 Crypto Briefing: "Both models scored 76.4."
        self.assertTrue(_is_key_signal_generic("Both models scored 76.4."))
        # run-28 alfw: "79.55 on BFCL v4 leads its row"
        self.assertTrue(_is_key_signal_generic(
            "There are genuine strengths: 79.55 on BFCL v4 leads its row, "
            "and Terminal-Bench 2.0 jumps from GigaChat 3.5's 30.30 to 71.26."))
        # run-30 OrcaRouter: "65.72, the highest figure in that row"
        self.assertTrue(_is_key_signal_generic(
            "HealthBench Professional — 65.72, the highest figure in that row."))

    def test_bare_number_without_cue_still_does_not_mint(self):
        self.assertFalse(_is_key_signal_generic("The model arrived in 2024."))
        self.assertFalse(_is_key_signal_generic("The team met on Tuesday."))

    def test_x_post_headline_numbers_mint(self):
        # run-29 primary minted ZERO key signals before RC11.
        r = analyze(X_POST_TEXT, source_type="primary",
                    source_name="Liquid AI (@liquidai)",
                    source_url="https://x.com/liquidai/status/1999999999999999999")
        ks = " ".join(r["signal_brief"]["key_signals"])
        self.assertIn("76.4", ks)
        self.assertIn("100+", ks)


# --- B2: one source of truth for key_signals -------------------------------

class TestKeySignalsSingleSource(unittest.TestCase):
    def test_top_level_equals_brief(self):
        r = analyze(TABLE_HEAVY_TEXT, source_type="secondary",
                    source_name="Sber GigaChat team",
                    source_url="https://giga.chat/blog/gigachat-4-tekhnicheskij-otchet")
        self.assertEqual(r["key_signals"], r["signal_brief"]["key_signals"])
        self.assertTrue(len(r["key_signals"]) > 0)
        # No raw pipe row survives into the brief.
        self.assertFalse(any(s.strip().startswith("|") for s in r["key_signals"]))

    def test_table_row_normalised_not_raw_pipe(self):
        # run-30 model card: "| Activated parameters per token | 25B |"
        # used to appear verbatim in the brief.
        card = (
            "# inclusionAI/LingSante-3.1-flash\n\n"
            "LingSante-3.1-flash is a 560-billion-parameter medical model.\n\n"
            "| Activated parameters per token | 25B |\n"
            "| Total parameters | 560B |\n"
        )
        r = analyze(card, source_type="primary", source_name="inclusionAI",
                    source_url="https://huggingface.co/inclusionAI/LingSante-3.1-flash")
        self.assertFalse(any(s.strip().startswith("|") for s in r["key_signals"]))
        self.assertTrue(any("25B" in s for s in r["key_signals"]))


# --- B3: headlines and table-header lines are never key signals ----------

class TestHeadlinesNeverSignals(unittest.TestCase):
    def test_headline_line_not_a_key_signal(self):
        # run-27 CnEVPost headline carries the numbers ($1.2T) but
        # is the headline, not a signal.
        text = (
            "Nio goes all-in on AI at 12th anniversary tech day, sees over $1.2 trillion "
            "in auto AI value — CnEVPost\n\n"
            "NIO unveiled its next-generation AI platform at its 12th anniversary tech day. "
            "The company says the auto AI market will reach $1.2 trillion by 2035, and NIO will "
            "invest 40% of its research budget in AI. "
            "NIO delivered 78% more vehicles in the quarter, and its gross margin rose to 54%.\n"
        )
        r = analyze(text, source_type="secondary", source_name="CnEVPost",
                    source_url="https://cnevpost.example/nio-ai-day")
        for sig in r["signal_brief"]["key_signals"]:
            self.assertNotIn("Nio goes all-in on AI", sig)

    def test_columns_header_line_not_a_key_signal(self):
        # run-28 primary: "Columns: GigaChat 4 708B, ..." is a table
        # header line, not a signal. The header here is the REAL
        # 7-column one from the frozen feed — the old 2-header
        # fixture tested an invented shape (R28-07: the real feed
        # names all 7 columns).
        text = (
            "Reasoning results (Table 7, code and general). Columns: GigaChat 4 708B, "
            "GigaChat 3.5 Ultra 432B, DeepSeek V4 Flash 0731, GLM-5.3, DeepSeek 4.1 1017, "
            "Qwen 3.5 397B, Mistral 4 Large.\n\n" + TABLE_HEAVY_TEXT
        )
        r = analyze(text, source_type="secondary",
                    source_name="Sber GigaChat team",
                    source_url="https://giga.chat/blog/gigachat-4-tekhnicheskij-otchet")
        for sig in r["signal_brief"]["key_signals"]:
            self.assertFalse(sig.startswith("Columns:"))


if __name__ == "__main__":
    unittest.main()

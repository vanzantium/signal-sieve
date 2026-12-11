"""Synthetic negative/positive pairs for the Dec 10 maintenance review."""
import unittest
from signal_compare import (
    _generic_split_sentences, compare_documents, extract_date_claims,
    extract_generic_quantitative_claims, extract_numeric_claims,
)


def claims(text):
    mapped = extract_numeric_claims(text)
    return mapped + extract_generic_quantitative_claims(text, "Example", mapped)


def numbers(text, metric):
    return [c["numeric_value"] for c in claims(text) if c.get("metric") == metric]


class MaintenanceGuards(unittest.TestCase):
    def test_sample_size_is_not_a_score(self):
        for text in (
            "On the seven public English datasets, Transcribe 2 achieves a WER of 4.39%.",
            "On the seven-dataset English average, Transcribe 2 scored 4.39% WER.",
            "On the 7 public English datasets, Transcribe 2 scored 4.39% WER.",
        ):
            with self.subTest(text=text):
                self.assertNotIn(7, numbers(text, "score"))
                self.assertIn(4.39, numbers(text, "word error rate"))
        self.assertIn(7, numbers("The team used seven datasets.", "datasets"))
        self.assertIn(7, numbers("The benchmark recorded a score of 7.", "score"))

    def test_same_sample_size_does_not_create_agreement(self):
        report = compare_documents([
            {"source_name": "Source A", "text":
             "On the seven public English datasets, Transcribe 2 achieves a WER of 4.39%."},
            {"source_name": "Source B", "text":
             "On the seven-dataset English average, Transcribe 2 scored 4.39% WER."},
        ])
        self.assertFalse(any("|score|" in c.get("entity_key", "")
                             for c in report["shared_claims"]))

    def test_duration_context_does_not_turn_into_four_models(self):
        text = "In the first four full days, we measured usage for Gemini 4 Neon models."
        self.assertNotIn(4, numbers(text, "models"))
        self.assertIn(4, numbers("We shipped four Gemini 4 models.", "models"))

    def test_four_models_do_not_align_with_a_four_day_window(self):
        report = compare_documents([
            {"source_name": "Source A", "text": "We shipped four Gemini 4 models."},
            {"source_name": "Source B", "text":
             "During each model's first four full days post-launch, we measured usage."},
        ])
        self.assertFalse(any("|models|" in c.get("entity_key", "")
                             for c in report["shared_claims"]))

    def test_month_abbreviation_rejoins_date_not_sentences_or_lines(self):
        self.assertEqual(_generic_split_sentences(
            "We published in Oct. The team had 15 seats."),
            ["We published in Oct.", "The team had 15 seats."])
        self.assertEqual(_generic_split_sentences("Month: Oct.\n12 seats are free."),
                         ["Month: Oct.", "12 seats are free."])
        self.assertEqual(_generic_split_sentences("We ship Oct. 8. Then we wait."),
                         ["We ship Oct. 8.", "Then we wait."])
        self.assertIn("10-08", {d["date_key"]
                                for d in extract_date_claims("We ship Oct. 8.")})

    def test_rating_does_not_cross_over_into_grants(self):
        text = "We scored 1120 Elo. We saved logs. Grants include 150 for each team."
        self.assertIn(1120, numbers(text, "score"))
        self.assertNotIn(150, numbers(text, "score"))

    def test_dataset_size_versus_resolution(self):
        self.assertIn(2000, numbers("We built a dataset of 2K images.", "images"))
        self.assertNotIn(2000, numbers("We built a dataset of 2K images.", "resolution"))
        self.assertIn(2000, numbers("We can generate 2K images natively.", "resolution"))


if __name__ == "__main__":
    unittest.main()

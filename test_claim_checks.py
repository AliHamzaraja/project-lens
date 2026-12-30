import unittest
from unittest.mock import patch

import app
import pdf_evidence
from test_group_reliability import passage, reply


class ClaimChecks(unittest.TestCase):
    def setUp(self):
        self.hits = [passage("North", "Mia Lee served as interim director. Jon Moss became permanent director."),
                     passage("South", "Kim Long served as interim director.")]
        self.pair = "Who was interim director at North and interim director at South?"

    def run_replies(self, question, *answers):
        with patch.object(app, "ollama", side_effect=[reply(s) for s in answers]):
            return app.generate(question, self.hits)

    def test_missing_second_document(self):
        result = self.run_replies(self.pair, "Mia Lee [1].", "Mia Lee [1]. Kim Long [2].")
        self.assertEqual(result["retry_reason"], "incomplete_comparison")
        self.assertEqual(result["mode"], "generated")

    def test_one_sided_excerpt_replaced(self):
        result = self.run_replies(self.pair, "Mia Lee", "Mia Lee")
        self.assertEqual(result["mode"], "extractive")

    def test_both_excerpts(self):
        result = self.run_replies(self.pair, "No citation", "No citation")
        self.assertEqual(result["mode"], "extractive")
        self.assertIn("Kim Long", result["answer"])

    def test_ambiguous_filename(self):
        self.hits.append(passage("North_Appendix", "Other information."))
        self.assertFalse(pdf_evidence.named_pair(self.pair, self.hits))

    def test_invented_prior_role(self):
        wrong = "Jon Moss became permanent director after serving as interim director [1]."
        result = self.run_replies("Who became permanent director at North?", wrong, wrong)
        self.assertEqual(result["reason"], "role_history_conflict")
        self.assertEqual(result["mode"], "abstained")

    def test_explanation_retry(self):
        self.hits.append(dict(passage("North", "The bridge closed because a beam cracked during the night."), page=2))
        self.hits[0]["text"] = "The bridge closed on Tuesday."
        line = "The bridge closed because a beam cracked during the night "
        result = self.run_replies("Why did the bridge close?", line+"[1].", line+"[3].")
        self.assertEqual(result["retry_reason"], "reason_citation_mismatch")
        self.assertEqual(result["mode"], "generated")

    def test_wrong_person_correct_citation(self):
        wrong = "Jon Moss [1]. Kim Long [2]."
        result = self.run_replies(self.pair, wrong, wrong)
        self.assertEqual(result["mode"], "extractive")
        self.assertIn("Mia Lee served as interim director", result["answer"])
        self.assertNotIn("Jon Moss", result["answer"])

    def test_ambiguous_role_no_automatic_quote(self):
        self.hits[0]["text"] += " Ken Fox was interim director."
        self.assertFalse(pdf_evidence.paired_roles(self.pair, self.hits, {"North", "South"}))

    def test_repeated_wrong_page_declined(self):
        self.hits.append(dict(passage("North", "The line closed because a wire snapped during the night."), page=2))
        text = "The line closed because a wire snapped during the night [1]."
        result = self.run_replies("Why did the line close?", text, text)
        self.assertEqual(result["mode"], "abstained")

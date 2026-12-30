import unittest
from unittest.mock import patch

import app
import pdf_evidence as evidence
from test_group_reliability import passage, reply


class ReplayValidation(unittest.TestCase):
    def setUp(self):
        self.q = "Which team originally counted 930 tickets, and what did it exclude from the final tally?"
        self.hits = [passage("Red", "The original total was 930 tickets. The final total was 870 after removing duplicates."),
                     passage("Blue", "The final count was 930 tickets.")]
        self.answer = "The initial total was 930 tickets. The final total excluded duplicates and was 870 [1]."

    def test_stage_pair(self):
        with patch.object(app, "ollama", return_value=reply(self.answer)):
            result = app.generate(self.q, self.hits)
        self.assertEqual(result["mode"], "generated")
        self.assertTrue(result["answer"].startswith("Red — "))

    def test_stage_mismatch(self):
        eligible = evidence.count_sources(self.q, self.hits)
        for text in ("The original total was 870. The final total was 930.",
                     "The original total was 930. The final total was 880.",
                     "The original total was 930. The final total was not 870.",
                     "The original total was 930. A total of 870 followed."):
            self.assertTrue(evidence.count_mismatch(self.q, text, ["1"], eligible))

    def test_verified_header(self):
        header = '[1] PDF "Red.pdf", page 1: '
        self.assertEqual(evidence.normalize_headers(header + "930 tickets", self.hits),
                         "[1] Red — 930 tickets")
        for bad in (header.replace("[1]", "[2]"), header.replace("Red", "Blue"),
                    header.replace("page 1", "page 2")):
            self.assertEqual(evidence.normalize_headers(bad, self.hits), bad)

    def test_unique_sentence(self):
        q = "What happened to the damaged tickets at Red?"
        sentence = "The damaged tickets were transferred to storage."
        hits = [passage("Red", sentence), passage("Blue", "Some tickets were lost.")]
        with patch.object(app, "ollama", return_value=reply(sentence)):
            row = app.generate(q, hits)
        self.assertEqual(row["mode"], "extractive")
        self.assertIn("[1]", row["answer"])
        self.assertIsNone(evidence.exact_uncited(q, sentence, hits + [passage("Blue", sentence)]))
        self.assertIsNone(evidence.exact_uncited(q, sentence, [passage("Red", "Claim: " + sentence)]))
        self.assertIsNone(evidence.exact_uncited(q.replace("Red","Blue"), sentence, hits))

import unittest
from unittest.mock import patch

import app
import benchmark
import pdf_evidence
from test_group_reliability import passage, reply


class CauseComparisonTests(unittest.TestCase):
    def setUp(self):
        self.q = "What caused the shutdown in each report?"
        self.hits = [passage("Birch", "Investigators suspected a cracked seal. Tests ruled it out."),
                     passage("Lake", "Inspectors traced the shutdown to a cracked seal."),
                     passage("Birch", "The review confirmed a failed motor caused the shutdown.")]
        self.pick = reply('{"choice":1}')

    def test_separate_documents_and_exact_quotes(self):
        for hits in (self.hits, self.hits[::-1]):
            with patch.object(app, "ollama", return_value=self.pick) as chat:
                result = app.generate(self.q, hits, "test")
            self.assertEqual(chat.call_count, 2)
            prompt = chat.call_args_list[0].kwargs["messages"][1]["content"]
            self.assertNotIn(self.hits[1]["text"], prompt)
            self.assertIn("Tests ruled it out", prompt)
            self.assertNotIn("suspected", result["answer"])
            self.assertEqual(result["reason"], "cause_excerpts")
            for hit in self.hits[1:]:
                self.assertIn(hit["text"] + '” [' + str(hits.index(hit)+1) + ']', result["answer"])

    def test_reject_uncertain_or_missing(self):
        for sentence in ("It wasn’t caused by wear.", "The shutdown was not caused by wear.", "Wear might have caused it.",
                         "A failure caused the shutdown?", "Tests ruled out damage.",
                         "The initial report blamed fatigue.", "The unconfirmed cause was heat."):
            self.assertFalse(pdf_evidence.final_cause(sentence))
        with patch.object(app, "ollama") as chat:
            result = app.generate(self.q, self.hits[:2], "test")
            chat.assert_not_called()
        self.assertEqual(result["reason"], "unclear_cause")

    def test_no_partial_answer(self):
        with patch.object(app, "ollama", side_effect=[self.pick, reply('{"choice":0}')]):
            self.assertEqual(app.generate(self.q, self.hits)["mode"], "abstained")

    def test_other_intents(self):
        for q in ("What caused the initially suspected problem in both reports?",
                  "Which site ruled out wear?", "What did both reports blame initially?",
                  "What caused the shutdown and what was ruled out in each report?"):
            self.assertFalse(pdf_evidence.cause_comparison(q, self.hits))
        self.assertFalse(pdf_evidence.cause_comparison(self.q, self.hits[1:]))

    def test_benchmark_case(self):
        data = benchmark.load_suite("hard")
        selection, q, gold, expected = data["cases"][30]
        labels = ["Valley6", "Summit6", "Summit5", "Valley5", "Summit3", "Valley3"]
        hits = [passage(k[:-1], data["pages"][k[:-1]][int(k[-1])-1]) for k in labels]
        with patch.object(app, "ollama", return_value=self.pick):
            result = app.generate(q, hits, "test")
        def score():
            return benchmark.audit(result, hits, expected, set(gold.split()), labels, gold.split())
        self.assertTrue(score()["excerpt_match"])
        self.assertFalse(score()["citation_check"])
        result["answer"] = result["answer"].replace("damaged cable", "damaged cable and wire")
        self.assertFalse(score()["excerpt_match"])

import re
import unittest
from unittest.mock import patch

import app
import benchmark
import pdf_rank
from pdf_search import extract
from test_pdf import fixture


class HardSuiteTests(unittest.TestCase):
    def test_pdf_round_trip_and_labels(self):
        data = benchmark.load_suite("hard")
        lookup = {}
        for name, pages in data["pages"].items():
            count, skipped, chunks = extract(fixture(*pages))
            self.assertEqual(count, len(pages))
            self.assertEqual(skipped, [])
            self.assertEqual(chunks, list(enumerate(pages, 1)))
            lookup.update({name + str(i): body for i, body in chunks})
        for _, question, targets, patterns in data["cases"]:
            text = " ".join(lookup[t] for t in targets.split())
            for pattern in patterns:
                self.assertRegex(text, re.compile(r"\b(?:" + pattern + r")\b", re.I), question)

    def test_scoring_distinguishes_partial_coverage(self):
        rows = []
        for ranked in (["a", "c", "b"], ["b", "d"]):
            gold = ["a", "b"]
            rows.append(dict(gold=gold, ranked=ranked, **benchmark.metrics(ranked, set(gold), 3)))
        summary = benchmark.summarize(rows, [], 3)["summary"]
        self.assertEqual(summary["relevant_first"], 2)
        self.assertEqual(summary["all_pages@3"], 1)
        self.assertEqual(summary["Recall@3"], .75)

    @patch.object(app, "DENSE", None)
    @patch.object(pdf_rank, "MODE", "coverage")
    def test_replay_and_isolation(self):
        with patch.object(app, "ollama", side_effect=AssertionError):
            report = benchmark.run(3, [], suite="hard")
            report["config"] = {"suite": "hard", "k": 3}
            self.assertEqual(benchmark.rescore(report), report)
        self.assertEqual(len(report["rows"]), 40)
        self.assertEqual(report["summary"]["unsupported"], 8)
        self.assertEqual(len(benchmark.load_suite("original")["cases"]), 24)
        report["config"]["suite"] = "original"
        with self.assertRaises(ValueError):
            benchmark.rescore(report)

import re
import unittest
from collections import Counter

import benchmark
from pdf_search import extract
from test_pdf import fixture


class UnseenSuiteTests(unittest.TestCase):
    def test_separate_material_and_mix(self):
        data = benchmark.load_suite("unseen")
        questions = {row[1] for row in data["cases"]}
        self.assertEqual(len(questions), 40)
        self.assertEqual(Counter(len(row[2].split()) for row in data["cases"]),
                         {0: 8, 1: 24, 2: 8})
        for suite in ("original", "hard"):
            old = benchmark.load_suite(suite)
            self.assertTrue(questions.isdisjoint(row[1] for row in old["cases"]))
            self.assertTrue(set(data["pages"]).isdisjoint(old["pages"]))

    def test_pdf_text_and_gold_mapping(self):
        data = benchmark.load_suite("unseen")
        for name, pages in data["pages"].items():
            count, skipped, chunks = extract(fixture(*pages))
            self.assertEqual((count, skipped), (8, []))
            self.assertEqual(chunks, list(enumerate(pages, 1)))
        for selection, question, labels, patterns in data["cases"]:
            if not labels:
                self.assertEqual(patterns, [])
                continue
            for name, label, pattern in zip(selection.split(), labels.split(), patterns, strict=True):
                matches = [name + str(i) for i, text in enumerate(data["pages"][name], 1)
                           if re.search(r"\b(?:" + pattern + r")\b", text, re.I)]
                self.assertEqual(matches, [label], question)

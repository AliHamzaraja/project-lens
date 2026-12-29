import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import benchmark
import pdf_rank
import pdf_search
from test_pdf import fixture


class BenchmarkTests(unittest.TestCase):
    def test_metrics(self):
        scores = benchmark.metrics(["c", "a"], {"a", "b"}, 3)
        self.assertEqual(scores, dict(recall=.5, precision=1/3, rr=.5))
        self.assertEqual(benchmark.metrics([], {"x"}, 3)["rr"], 0)

    def test_citation_and_terms_separate(self):
        hits = [{"text": "Ages 23 and 42."}, {"text": "Age 23."}]
        def check(text):
            return benchmark.audit(dict(mode="generated", answer=text), hits, ["42"], {"x"}, ["x","y"])
        self.assertFalse(check("42 [2]")["citation_check"])
        self.assertFalse(check("42 [9]")["citation_check"])
        self.assertFalse(check("47 [1]")["citation_check"])
        self.assertTrue(check("42 [1]")["citation_check"])
        self.assertFalse(check("142 [1]")["expected_terms"])

    @patch.object(pdf_rank, "MODE", "coverage")
    def test_document_order(self):
        a, b = {"text":"Room number"}, {"text":"West room number"}
        for groups in ([[a],[b]], [[b],[a]]):
            self.assertIs(pdf_rank.order("West room", groups)[0], b)

    @patch.object(pdf_rank, "MODE", "cross")
    @patch.object(pdf_rank, "encoder")
    def test_cross_candidates(self, encoder):
        doc = pdf_search.Document(fixture(*["Rail travel " + str(i) for i in range(5)]), "file.pdf")
        encoder.return_value.predict.return_value = [0,1,2,3,4]
        hits = doc.search("Rail")
        pairs = encoder.return_value.predict.call_args.args[0]
        self.assertEqual(len(pairs), 5)
        self.assertEqual([h["text"] for h in hits], [text for _, text in pairs[::-1][:3]])

    @patch.object(pdf_rank, "MODE", "cross")
    @patch.object(pdf_rank, "encoder")
    def test_preserve_focus_and_coverage(self, encoder):
        a, b, c = {"text":"a"}, {"text":"b","focus":{"kind":"cell"}}, {"text":"c"}
        encoder.return_value.predict.return_value = [4,0,1]
        self.assertEqual(pdf_rank.order("q", [[a,b],[c]]), [b,c,a])
        encoder.return_value.predict.return_value = [float("nan"),1]
        with self.assertRaises(HTTPException):
            pdf_rank.order("q", [[a,b]])

    @patch.dict(os.environ, LENS_CHUNKS="sentence")
    def test_sentence_boundary(self):
        words = [str(i) for i in range(420)]
        words[155] += "."
        chunks = [c.split() for c in pdf_search.split_page(" ".join(words))]
        self.assertEqual(len(chunks[0]), 156)
        self.assertEqual(chunks[0][-30:], chunks[1][:30])
        self.assertEqual(chunks[0]+sum([c[30:] for c in chunks[1:]], []), words)

    def test_excerpt_is_separate(self):
        def check(page, text, pattern):
            result = dict(mode="extractive", answer=f"PDF excerpt [1] (page {page}) — “{text}”")
            return benchmark.audit(result, [{"page": 2, "text": "Enrolled 143 students."}],
                                   [pattern], {"z"}, ["z"])
        row = check(2, "143", "143")
        self.assertTrue(row["excerpt_match"])
        self.assertFalse(row["expected_terms"])
        self.assertFalse(row["citation_check"])
        self.assertFalse(check(2, "43", "43")["excerpt_match"])
        self.assertFalse(check(2, "students", "2")["excerpt_match"])
        self.assertFalse(check(3, "143", "143")["excerpt_match"])
        self.assertFalse(check(2, "someone", "someone")["excerpt_match"])

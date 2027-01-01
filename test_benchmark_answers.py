import unittest
from unittest.mock import Mock

import benchmark_answers as ba


def example(rank="coverage"):
    return dict(case=1, rank=rank, question="Who led each team?", gold=["Aster1", "Birch1"],
                patterns=["Sam Lane", "Ann Bell"], ranked=["Birch1", "Aster1"],
                hits=[dict(text="Ann Bell led Birch.", filename="Birch.pdf", page=1),
                      dict(text="Sam Lane led Aster.", filename="Aster.pdf", page=1)], results={})


class AnswerBenchmarkTests(unittest.TestCase):
    def test_swapped_citations(self):
        for answer, verdict in [
            ("Aster: Sam Lane [2]. Birch: Ann Bell [1].", "generated_match"),
            ("Aster: Sam Lane [1]. Birch: Ann Bell [2].", "review"),
            ("Aster: Ann Bell [2]. Birch: Sam Lane [1].", "review"),
            ("Aster: Sam Lane [2]. Birch: Ann Bell [3].", "review")]:
            item = ba.score(example(), dict(mode="generated", answer=answer))
            self.assertEqual(item["verdict"], verdict, answer)

    def test_verify_exact_quotes_by_page(self):
        answer = "“Sam Lane led Aster.” [2]\n\nBirch.pdf — “Ann Bell led Birch.” [1]"
        for text, expected in [(answer, True), (answer.replace("led", "ran"), False),
                              (answer.replace("[2]", "[1]"), False),
                              (answer.replace("Birch.pdf", "Wrong.pdf"), False)]:
            self.assertEqual(ba.matched(ba.score(example(), dict(mode="extractive", answer=text))), expected)

    def test_negative_cases(self):
        row = dict(example(), gold=[], patterns=[])
        for mode, verdict in [("generated", "unsupported_output"), ("skipped", "no_hits"),
                              ("abstained", "abstained")]:
            self.assertEqual(ba.score(row, dict(mode=mode, answer="test"))["verdict"], verdict)
        with self.assertRaises(RuntimeError):
            ba.score(row, dict(mode="offline", answer=""))

    def test_identical_context_and_paired_changes(self):
        def runner(question, hits, model):
            self.assertEqual(len(hits), 2)
            if hits.pop().get("promoted"):
                return dict(mode="generated", answer="Aster: Sam Lane [2]. Birch: Ann Bell [1].")
            return dict(mode="abstained", answer="")
        rows = [example(rank) for rank in ba.RANKS]
        rows[1]["hits"][1]["promoted"] = True
        report = ba.evaluate(rows, runner)
        for tag in ba.MODELS:
            self.assertEqual(report["coverage_to_evidence"][tag]["gained_matches"], [1])
            self.assertEqual(report["summary"][tag]["coverage"]["combined_matches"], 0)

    def test_empty_search_skips_model(self):
        rows = [dict(example(rank), hits=[], ranked=[], gold=[], patterns=[]) for rank in ba.RANKS]
        runner = Mock()
        report = ba.evaluate(rows, runner)
        runner.assert_not_called()
        self.assertEqual(report["summary"][ba.MODELS[0]]["coverage"]["unsupported_outcomes"], {"no_hits": 1})

    def test_verified_pdf_excerpt(self):
        row = dict(example(), gold=["Aster1"], patterns=["Sam Lane"])
        for ref, page, text, ok in [(2, 1, "Sam Lane", True), (2, 1, "led", False),
                                    (2, 3, "Sam Lane", False), (1, 1, "Sam Lane", False),
                                    (2, 1, "Sam Lane won", False)]:
            answer = f"PDF excerpt [{ref}] (page {page}) — “{text}”"
            self.assertEqual(ba.matched(ba.score(row, dict(mode="extractive", answer=answer))), ok)

    def test_incomplete_replay(self):
        with self.assertRaises(ValueError):
            ba.rescore(dict(config=dict(suite="unseen"), rows=[]))

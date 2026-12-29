import os
import unittest
from unittest.mock import patch

import benchmark_chunks as bench


class ChunkBenchmarkTests(unittest.TestCase):
    def test_position_sweep(self):
        for name, offset, page, cases in bench.pages():
            self.assertGreater(len(page.split()), 360)
            for question, span in cases:
                self.assertEqual(page.count(span), 1, (name, offset, question))
                self.assertNotIn(question, page)

    def test_complete_evidence_in_one_hit(self):
        hits = [{"text": text} for text in ["north", "intake", "other", "north intake"]]
        self.assertIsNone(bench.rank("north intake", hits))
        self.assertEqual(bench.rank("north intake", hits[1:]), 3)

    def test_paired_pdf_run(self):
        import app
        import pdf_rank
        with patch.object(app, "DENSE", None), patch.object(pdf_rank, "MODE", "coverage"), \
                patch.dict(os.environ, LENS_CHUNKS="original"):
            result = bench.run()
            self.assertEqual(os.environ["LENS_CHUNKS"], "original")
        summary = result["summary"]
        self.assertEqual(summary["trials"], 176)
        self.assertEqual(summary["questions"], 8)
        self.assertEqual(summary["sentence"]["top3"] - summary["fixed"]["top3"],
                         summary["gained"] - summary["lost"])
        for mode in ("fixed", "sentence"):
            stats = summary[mode]
            self.assertLessEqual(stats["first"], stats["top3"])
            self.assertLessEqual(stats["top3"], stats["intact"])
            self.assertLessEqual(stats["intact"], summary["trials"])
        self.assertTrue(any(r["fixed"]["intact"] != r["sentence"]["intact"]
                            for r in result["rows"]))

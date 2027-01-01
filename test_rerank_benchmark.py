import unittest
from unittest.mock import patch

import app
import benchmark_rerank as br
import pdf_rank


class RerankTests(unittest.TestCase):
    def test_ndcg(self):
        self.assertEqual(br.ndcg(dict(gold=["a", "b"], ranked=["b", "a"])), 1)
        self.assertAlmostEqual(br.ndcg(dict(gold=["b"], ranked=["a", "b"])), .63093, places=5)
        self.assertEqual(br.ndcg(dict(gold=["a"], ranked=["b", "c", "d", "a"])), 0)

    def test_lost_page_despite_improved_rank(self):
        row = dict(question="Who?", selection="test", gold=["a", "b"], ranked=["c", "a", "b"], rr=.5)
        change, = br.changes([row], [dict(row, ranked=["a", "c", "d", "b"], rr=1)])
        self.assertEqual(change["lost"], ["b"])
        self.assertEqual(change["rr_delta"], .5)
        with self.assertRaises(ValueError):
            br.changes([row], [dict(row, selection="other")])

    def test_matched_pool(self):
        def fake_run(*args, **kwargs):
            return pdf_rank.order("q", [[dict(text=str(i)) for i in range(6)]])
        with patch.object(br.benchmark, "run", fake_run), patch.object(pdf_rank, "encoder") as enc:
            enc.return_value.predict.side_effect = lambda pairs, **kw: list(range(len(pairs)))
            self.assertEqual(br.evaluate("cross3", "hard")[0]["text"], "2")
            self.assertEqual(br.evaluate("cross10", "hard")[0]["text"], "5")
            self.assertEqual(br.evaluate("coverage", "hard")[0]["text"], "0")

    @patch.object(app, "DENSE", None)
    def test_offline_three_modes(self):
        with patch.object(pdf_rank, "encoder") as enc, patch.object(app, "ollama", side_effect=AssertionError):
            enc.return_value.predict.side_effect = lambda pairs, **kw: [0.] * len(pairs)
            report = br.run("hard", 1)
            self.assertTrue(enc.called)
            for mode in br.MODES:
                self.assertEqual(len(report["runs"][mode][0]["rows"]), 40)
                self.assertIn("p95_search_ms", report["summary"][mode])

    def test_rotating_order_and_latency(self):
        rows = [dict(question="q", selection="a", ranked=["a"], gold=["a"], search_ms=2)]
        with patch.object(br, "evaluate", return_value=dict(rows=rows, summary={})) as evaluate:
            report = br.run("hard", 3)
            self.assertEqual([c.args[0] for c in evaluate.call_args_list[::3]], list(br.MODES))
            self.assertEqual(report["summary"]["cross3"]["median_search_ms"], 2)

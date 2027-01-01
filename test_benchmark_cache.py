import os
import unittest
from unittest.mock import patch

import numpy as np

import benchmark_cache as bench


class CacheBenchmarkTests(unittest.TestCase):
    def test_nearest_rank(self):
        self.assertEqual(bench.percentiles(range(1, 21)), {"p50": 10, "p95": 19})
        with self.assertRaises(ValueError):
            bench.percentiles([float("nan")])

    def test_order_and_content(self):
        a = dict(document_id="a", page=1, text="one")
        b = dict(a, text="two")
        self.assertNotEqual(bench.signature([a, b]), bench.signature([b, a]))
        self.assertNotEqual(bench.signature([a]), bench.signature([dict(a, page=2)]))

    def test_broken_cache_and_changed_passages_fail(self):
        def broken(i, enabled):
            return dict(cache="miss" if enabled else "off", retrieval_ms=5,
                        ranking_ms=1, total_ms=6, signature=str(enabled))
        report = bench.measure(broken, lambda: None, 1, 1)
        self.assertEqual(len(report["failures"]), 3)

    def test_real_endpoint(self):
        import app
        import pdf_rank
        with patch.dict(os.environ, {"LENS_QUERY_CACHE": "0", "CHROMA_DIR": ""}), \
                patch.object(app, "DENSE", "mock"), patch.object(app, "embed", lambda xs: np.ones((len(xs), 4))), \
                patch.object(app, "neural_configured", return_value=True), patch.object(pdf_rank, "encoder") as encoder:
            encoder.return_value.predict.side_effect = lambda pairs, **kwargs: np.arange(len(pairs))
            report = bench.run("evidence", 2, 3)
            self.assertTrue(encoder.called)
            self.assertEqual(os.environ["LENS_QUERY_CACHE"], "0")
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["summary"]["repeat_on"]["cache"], {"hit": 6})
        self.assertEqual(report["summary"]["unique_on"]["cache"], {"miss": 6})
        self.assertEqual(report["summary"]["repeat_off"]["cache"], {"off": 6})
        self.assertEqual([s["enabled"] for s in report["samples"][::6]], [False, True, True, False])

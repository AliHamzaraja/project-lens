import json
import unittest
from unittest.mock import patch

import app
from test_group_reliability import passage, reply


class RecoveryTests(unittest.TestCase):
    def run_case(self, question, hits, ids):
        responses = [reply("Unverified prose."), reply("Unsupported 999."),
                     reply(json.dumps({"choices": ids}))]
        with patch.object(app, "ollama", side_effect=responses):
            return app.run_model(question, hits, "test")

    def test_sources_and_roles(self):
        hits = [passage(key, f"{name} was interim lead. {other} became permanent lead.")
                for key, name, other in [('a', 'Jane', 'Sam'), ('b', 'Robin', 'Lou')]]
        q = "Who were the interim and permanent leads in both reports?"
        row = self.run_case(q, hits, [1, 2, 3, 4])
        self.assertEqual(row["reason"], "recovered_excerpt")
        self.assertTrue(row["retry"])
        self.assertIn('Lou became permanent lead.” [2]', row['answer'])
        self.assertNotIn('999', row['answer'])
        for selection in ([1, 2], [1, 2, 3]):
            self.assertEqual(self.run_case(q, hits, selection)["mode"], "abstained")

    def test_reject_bad_indexes_and_incomplete_dates(self):
        hits = [passage("a", "April had 42 tickets. April had 42 tickets and July had 32.")]
        q = "How many tickets in April and July?"
        for ids in ([True], [], [0], [3], [1], [2, 2], "2"):
            self.assertEqual(self.run_case(q, hits, ids)["mode"], "abstained")
        self.assertEqual(self.run_case(q, hits, [2])["mode"], "extractive")

    def test_no_fabricated_decision(self):
        hits = [passage("a", "The panel proposed a replacement. No replacement was approved.")]
        q = "Was the replacement approved?"
        self.assertEqual(self.run_case(q, hits, [1])["mode"], "abstained")
        self.assertEqual(self.run_case(q, hits, [2])["mode"], "extractive")

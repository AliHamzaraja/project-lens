import json
import unittest
from unittest.mock import patch

import app
import pdf_evidence
from replay_comparison import replay
from test_group_reliability import passage, reply


class ReportingContext(unittest.TestCase):
    def setUp(self):
        self.hits = [passage("North", "The original tally of 520 orders included refunds. "
                             "The final count excluded those refunds."),
                     passage("South", "The signed March statement recorded 520 orders.")]
        self.q = "Which site initially counted 520 orders, and what did it exclude from the final count?"

    def test_repair_keeps_followup(self):
        with patch.object(app, "ollama", side_effect=[
                reply("South had 520 orders [2]."),
                reply("North originally counted 520 orders and excluded refunds from the final count [1].")]) as fn:
            row = app.generate(self.q, self.hits)
        self.assertEqual(row["mode"], "generated")
        self.assertEqual(row["retry_reason"], "count_stage_mismatch")
        prompt = fn.call_args.kwargs["messages"][1]["content"]
        self.assertIn("excluded those refunds", prompt)
        self.assertNotIn("South", prompt)

    def test_wrong_stage(self):
        check = pdf_evidence.count_sources(self.q, self.hits)
        self.assertTrue(pdf_evidence.count_mismatch(self.q, "North finalized 520 orders [1].", ["1"], check))
        self.assertIsNone(pdf_evidence.count_sources("Which site had 520 orders?", self.hits))

    def test_causal_language(self):
        for verb in ["triggered", "brought about", "led to"]:
            self.assertTrue(pdf_evidence.final_cause(f"A fault {verb} the shutdown."))
            self.assertFalse(pdf_evidence.final_cause(f"A fault might have {verb} the shutdown."))
        hits = [passage("North", "Staff suspected heat. A surge triggered the alarm."),
                passage("South", "The alarm was traced to dust.")]
        with patch.object(app, "ollama", return_value=reply('{"choice":1}')):
            row = app.generate("What caused the alarm in each report?", hits)
        self.assertEqual(row["mode"], "extractive")
        self.assertIn("surge triggered", row["answer"])

    def test_replay_trace_is_optional(self):
        for h in self.hits:
            h["title"] = h["filename"]
        row = dict(question=self.q, model="llama3.2:3b", mode="abstained",
                   answer="old", sources_json=json.dumps(self.hits))
        with patch.object(app,"ollama",return_value=reply("South [2].")):
            self.assertNotIn("raw_attempts", replay(row))
            self.assertEqual(replay(row,True)["raw_attempts"], ["South [2]."]*2)

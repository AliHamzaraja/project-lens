import unittest
from unittest.mock import patch
import app
import pdf_group
from test_group_reliability import passage, reply


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.docs = [passage("a", "A tunnel remained a proposal. No decision was made."),
                     passage("b", "The panel deferred the rail extension.")]
        self.q = "What decisions are pending in both reports?"

    def test_local_ids_and_exact_sources(self):
        with patch.object(app, "ollama", return_value=reply('{"choice":1}')) as chat:
            row = app.run_model(self.q, self.docs, "test")
        self.assertEqual(row["mode"], "extractive")
        self.assertEqual(chat.call_count, 2)
        for i, call in enumerate(chat.call_args_list):
            self.assertEqual(call.kwargs["format"]["required"], ["choice"])
            prompt = call.kwargs["messages"][1]["content"]
            self.assertIn(self.docs[i]["text"], prompt)
            self.assertNotIn(self.docs[1-i]["text"], prompt)
            self.assertIn(self.docs[i]["text"]+'” ['+str(i+1)+']', row["answer"])

    def test_no_unverified_selection(self):
        for invalid in ('{"choice":-1}', '{"choice":0}', '{"choice":true}', '{"choice":2}',
                        '{"choice":1,"answer":"invented"}', 'not json'):
            with patch.object(app, "ollama", return_value=reply(invalid)):
                result = app.generate(self.q, self.docs)
            self.assertEqual(result["mode"], "abstained")

    def test_uncertainty_and_retry(self):
        docs = [passage("a", "They could not prove the cause."),
                passage("b", "The study did not determine the reason.")]
        with patch.object(app, "ollama", side_effect=[
                reply("{}"), reply('{"choice":1}'), reply('{"choice":1}')]):
            row = app.run_model("What could neither project establish?", docs, "test")
        self.assertTrue(row["retry"])
        self.assertIn("did not determine", row["answer"])
        self.assertIn("could not prove", row["answer"])

    def test_delay_formats_still_require_exact_values(self):
        docs = [passage("a", "We planned to start on May 5, 2025. We launched on May 8, 2025."),
                passage("b", "We planned to start on May 6, 2025. We launched on May 7, 2025.")]
        for value, status in (("3 days", "generated"), ("4 days", "abstained"), ("3.5 days", "abstained")):
            with patch.object(app, "ollama", return_value=reply('{"item0":"'+value+'","item1":1}')):
                row = app.generate("How many days was each project delayed?", docs)
            self.assertEqual(row["mode"], status)

    def test_cell_reference_is_separate_from_model_scores(self):
        h = passage("a", "North samples after removing duplicates.", [
            dict(header=["Totals", "North", "South"],
                 rows=[["Recorded after cleanup", "31", "29"], ["Accepted", "23", "20"]])])
        q = "How many North samples remained after removing duplicates?"
        hits = pdf_group.rank(q, [h, self.docs[1]])
        group = object.__new__(app.PdfGroup)
        group.name, group.missing, group.search = "pair", [], lambda query: hits
        with patch.object(app, "LIBRARY", None), patch.object(app, "active_pdf", return_value=group), \
                patch.object(app, "ollama", return_value=reply('{"answer":23}')) as model:
            result = app.compare(app.Comparison(question=q, document_ids=["lib_a","lib_b"], table_citation="auto"))
        self.assertEqual(result["calculation"]["result"], "31")
        self.assertTrue(all(r["mode"]=="abstained" for r in result["results"]))
        for call in model.call_args_list:
            self.assertNotIn("rail extension", str(call.kwargs["messages"]))

    def test_group_arithmetic_stays_independent(self):
        q = "How many more entries in April than March?"
        hits = [passage("a", "We logged 22 entries in April and 19 in March."), self.docs[1]]
        with patch.object(app, "ollama", return_value=reply('{"result":3,"source":1}')):
            self.assertEqual(app.generate(q, hits)["reason"], "arithmetic_verified")

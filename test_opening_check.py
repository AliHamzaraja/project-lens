import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import app
import pdf_group
from test_group_reliability import passage, reply


class TestOpening(unittest.TestCase):
    def setUp(self):
        self.hits = [passage("one", "Valley Market planned to launch on June 1, 2025. "
                             "The market began operations on June 1, 2025. Delivery was delayed by two days."),
                     passage("two", "Hill Farm planned to start on May 29, 2025. "
                             "The farm began operations on June 3, 2025.")]
        self.q = "Did Valley Market begin operations on time?"
        self.data = dict(planned="2025-06-01", actual="2025-06-01", verdict="yes")

    def test_wrong_verdict_retried(self):
        with patch.object(app,"ollama",side_effect=[reply(json.dumps(dict(self.data,verdict="no"))),
                                                    reply(json.dumps(self.data))]):
            row = app.run_model(self.q,self.hits,"test")
        self.assertTrue(row["retry"])
        self.assertIn("as planned. [1]",row["answer"])

    def test_bad_date_rejected(self):
        with patch.object(app,"ollama",return_value=reply(json.dumps(dict(self.data,actual="2025-06-03")))):
            self.assertEqual(app.generate(self.q,self.hits)["mode"],"abstained")

    def test_cross_month(self):
        q = "Did Hill Farm open on its originally planned date?"
        check = pdf_group.opening_check(q,self.hits)
        self.assertEqual(check["source"],2)
        self.assertIn("5 days",check["answer"])
        self.assertEqual(check["verdict"],"no")

    def test_ambiguous(self):
        self.assertIsNone(pdf_group.opening_check(self.q,self.hits*2))
        self.assertIsNone(pdf_group.opening_check("Did Valley Market open its cafe on time?",self.hits))
        self.assertIsNone(pdf_group.opening_check(self.q,self.hits[1:]))

    def test_python_separate(self):
        doc = SimpleNamespace(name="test",search=lambda question:self.hits)
        with patch.object(app,"active_pdf",return_value=doc),patch.object(app,"ollama",return_value=reply("No, [1].")):
            data=app.compare(app.Comparison(question=self.q,document_id="x"*32))
        self.assertEqual(data["calculation"]["verdict"],"yes")
        self.assertTrue(all(r["mode"]=="abstained" for r in data["results"]))

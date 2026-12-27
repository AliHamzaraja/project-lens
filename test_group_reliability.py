import json
import unittest
from unittest.mock import patch

import app
import pdf_group
import pdf_search


def passage(key, text, tables=None):
    return dict(document_id=key, filename=key+".pdf", page=1, text=text, tables=tables or [])


def reply(text):
    return {"message": {"content": text}}


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.pair = [passage("a", "The team planned to start on May 1, 2025. "
                            "It actually started on May 4, 2025."),
                     passage("b", "The lab planned to activate units on April 7, 2025.", [
                         dict(header=["Event", "North", "South"],
                              rows=[["First recording", "April 7", "April 9"],
                                    ["First public feed", "April 17", "April 17"]])])]

    def test_dates_and_delays(self):
        dates = pdf_group.schedule("When did both projects start?", self.pair)
        self.assertEqual([x["value"] for x in dates["fields"]],
                         ["2025-05-04", "2025-04-07", "2025-04-09"])
        q = "How many days was each project delayed?"
        with patch.object(app, "ollama", side_effect=[
                reply("{}"), reply(json.dumps(dict(item0="3", item1="0", item2="2"))) ]):
            result = app.generate(q, self.pair)
        self.assertEqual(result["reason"], "schedule_verified")
        self.assertEqual(result["attempts"], 2)
        self.assertIn("South — 2 days [2]", result["answer"])
        with patch.object(app, "ollama", return_value=reply("{}")):
            self.assertEqual(app.generate(q, self.pair)["mode"], "abstained")

    def test_invalid_and_ambiguous_dates(self):
        q = "When did both projects start?"
        self.assertIsNone(pdf_group.schedule(q, self.pair + self.pair))
        self.pair[1]["tables"][0]["rows"][0][1] = "April 31"
        self.assertIsNone(pdf_group.schedule(q, self.pair))

    def test_cells(self):
        hit = passage("c", "North samples after removing duplicates.", [
            dict(header=["Totals", "North", "South"],
                 rows=[["Recorded after cleanup", "31", "29"], ["Accepted", "23", "20"]])])
        q = "How many North samples remained after removing duplicates?"
        hits = pdf_group.rank(q, [self.pair[0], hit])
        self.assertEqual(hits[0]["focus"]["quote"], "31")
        self.assertIsNone(pdf_group.clean_count(q.replace("samples", "tickets"), hit))
        with patch.object(app, "ollama", return_value=reply('{"answer":23,"source":1}')):
            self.assertEqual(app.generate(q, hits)["mode"], "abstained")
        with patch.object(app, "ollama", return_value=reply('{"answer":31,"source":1}')):
            self.assertEqual(app.generate(q, hits)["reason"], "cell_verified")

    def test_arithmetic_boundaries(self):
        q = "How many more entries in April than March?"
        a = passage("a", "We logged 22 entries in April and 19 in March.")
        self.assertEqual(pdf_group.arithmetic(q, [self.pair[1], a])["source"], 2)
        self.assertIsNone(pdf_group.arithmetic(q, [a, passage("b", a["text"])]))
        self.assertIsNone(pdf_group.arithmetic(q, [
            passage("a", "22 entries in April."), passage("b", "19 entries in March.")]))

    def test_coverage_and_retry(self):
        q = "What could neither report establish?"
        with patch.object(app, "ollama", side_effect=[reply("Unclear."), reply("Unclear [1]. Unknown [2].")]):
            result = app.generate(q, self.pair)
            self.assertEqual(result["retry_reason"], "missing_citation")
            self.assertEqual(result["mode"], "generated")
        with patch.object(app, "ollama", return_value=reply("Unclear [1].")):
            self.assertEqual(app.generate(q, self.pair)["reason"], "incomplete_comparison")
        self.pair[0]["incomplete_group"] = True
        with patch.object(app, "ollama") as mock:
            self.assertEqual(app.generate(q, self.pair)["reason"], "missing_document")
            mock.assert_not_called()

    def test_word_forms(self):
        from test_pdf import fixture
        doc = pdf_search.Document(fixture("Rain caused flooding.", "Ice delayed construction."), "x.pdf")
        q = "What caused the delays in both projects?"
        self.assertEqual(doc.search(q, variants=pdf_group.expansion(q))[0]["page"], 2)
        self.assertFalse(pdf_group.expansion("What was the budget?"))

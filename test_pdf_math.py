import unittest
from unittest.mock import patch
import app
from pdf_math import calculate, check_response
from test_pdf import client, fixture, upload


class ArithmeticTests(unittest.TestCase):
    text = "Drivers logged 420 boardings in May and 588 in June."
    question = "How many more boardings occurred in June than May?"

    def calc(self, q, *texts):
        return calculate(q, [{"text": t, "page": i} for i,t in enumerate(texts, 1)])

    def test_original_failure(self):
        self.assertFalse(app.supported_details("168 [1]", [self.text]))
        result = self.calc(self.question, self.text)
        self.assertIn("588 − 420 = 168 [1]", result["answer"])

    def test_other_units_and_labels(self):
        text = "We saw 1,203 errors at North and 996 errors at South."
        for q, n in [("How many errors at North and South combined?", "2199"),
                     ("How many fewer errors at South than North?", "207"),
                     ("What is the difference in errors between South and North?", "207"),
                     ("What was the percentage change in errors from North to South?", "-17.21%")]:
            self.assertEqual(self.calc(q,text)["result"], n)

    def test_baseline(self):
        q = "What was the percentage change in boardings from May to June?"
        self.assertEqual(self.calc(q,self.text)["result"],"40%")
        self.assertIsNone(self.calc(q,self.text.replace("420","0")))

    def test_conflict_and_overlap(self):
        self.assertIsNone(self.calc(self.question,self.text,self.text.replace("588","777")))
        self.assertEqual(self.calc(self.question,self.text,self.text)["result"],"168")

    def test_skip_unsafe_pairs(self):
        for t in ("-420 boardings in May and 588 in June.", self.text.replace("588","588 trips"),
                  self.text.replace("420","about 420"), self.text.replace("May","June"),
                  self.text.replace("588","9"), self.text.replace("June","June 2020")):
            self.assertIsNone(self.calc(self.question,t))

    def test_output_and_source(self):
        calc = self.calc(self.question,"Unrelated text.", self.text)
        self.assertIsNone(check_response('{"result":168,"source":2}',calc,2))
        for raw, reason in [('{"result":168,"source":1}', "citation_mismatch"),
                            ('{"result":167,"source":2}', "wrong_number"),
                            ('{"result":168,"source":3}', "invalid_source_id"),
                            ('{"result":true,"source":2}', "invalid_format"),
                            ('{"result":"168","source":2}', "invalid_format"),
                            ('168 [2]', "invalid_format")]:
            self.assertEqual(check_response(raw,calc,2),reason)

    def test_numeric_retry(self):
        responses = [{"message":{"content":content}} for content in
                     ('bad format', '{"result":168,"source":1}')]
        with patch.object(app,"ollama",side_effect=responses) as chat:
            row = app.run_model(self.question,[{"text":self.text,"page":2}],app.MODELS[0])
            self.assertEqual(row["answer"],"168 [1]")
            self.assertEqual(row["retry_reason"],"invalid_format")
            self.assertTrue(row["retry"])
            self.assertNotIn("168",str(chat.call_args_list))

    def test_percent_response(self):
        q = "What was the percentage change in boardings from May to June?"
        with patch.object(app,"ollama",return_value={"message":{"content":'{"result":40.00,"source":1}'}}):
            row = app.run_model(q,[{"text":self.text,"page":2}],app.MODELS[0])
            self.assertEqual(row["answer"],"40% [1]")

    def test_ask_and_compare(self):
        key = upload(fixture(self.text)).json()["document_id"]
        body = dict(question=self.question, document_id=key)
        with patch.object(app, "ollama") as chat:
            self.assertEqual(client.post("/ask",json=body).json()["mode"], "search")
            result = client.post("/ask",json=dict(body, generate=True)).json()
            self.assertEqual(result["mode"], "calculated")
            chat.assert_not_called()
            def reply(endpoint, **kw):
                self.assertNotIn("168",str(kw["messages"]))
                self.assertIn("result", kw["format"]["properties"])
                content = ('{"source":1,"result":168}' if kw["model"] == app.MODELS[0]
                           else '{"source":1,"result":167}')
                return {"message":{"content":content}}
            chat.side_effect = reply
            data = client.post("/compare",json=body).json()
            self.assertEqual(data["calculation"]["result"],"168")
            a,b = data["results"]
            self.assertEqual(a["reason"],"arithmetic_verified")
            self.assertEqual(b["retry_reason"],"wrong_number")
            self.assertEqual(b["mode"],"abstained")

    def test_auto_cites_actual_passage(self):
        hits = [{"page": 4, "text": "Another line."}, {"page": 9, "text": self.text}]
        with patch.object(app, "ollama", return_value={"message":{"content":'{"result":168}'}}) as chat:
            row = app.run_model(self.question, hits, app.MODELS[0], True)
            self.assertEqual(row["answer"], "168 [2]")
            self.assertIn("Auto-cited", row["citation"])
            kw = chat.call_args.kwargs
            self.assertEqual(set(kw["format"]["properties"]), {"result"})
            self.assertNotIn("168", str(kw))

    def test_auto_rejects_bad_data(self):
        calc = self.calc(self.question, self.text)
        for raw in ['{"result":168,"source":1}', '{"result":false}', '{"result":"168"}',
                    '{"result":168,"result":168}', '{"result":NaN}', '{}']:
            self.assertEqual(check_response(raw,calc,1,True), "invalid_format")
        self.assertEqual(check_response('{"result":0}',calc,1,True), "wrong_number")

    def test_auto_percent_and_zero(self):
        q = "What was the percentage change in boardings from June to May?"
        for number, text in [("-28.57",self.text), ("0", self.text.replace("588","420"))]:
            with patch.object(app,"ollama",return_value={"message":{"content":'{"result":'+number+'}'}}):
                row = app.run_model(q,[{"page":2,"text":text}],app.MODELS[0],True)
                self.assertEqual(row["answer"],number+"% [1]")

    def test_auto_decline(self):
        with patch.object(app,"ollama",return_value={"message":{"content":'{"result":null}'}}) as chat:
            row = app.run_model(self.question,[{"page":2,"text":self.text}],app.MODELS[0],True)
            self.assertEqual(chat.call_count,1)
            self.assertEqual(row["reason"],"model_abstained")
            self.assertEqual(row["citation"],"N/A")

    def test_auto_mixed_results(self):
        key = upload(fixture(self.text)).json()["document_id"]
        def reply(endpoint, **kw):
            raw = '{"result":168}' if kw["model"]==app.MODELS[0] else '{"result":169}'
            return {"message":{"content":raw}}
        with patch.object(app,"ollama",side_effect=reply) as chat:
            result=client.post("/compare",json=dict(question=self.question,document_id=key,
                                                   table_citation="auto")).json()
            self.assertEqual(chat.call_count,3)
            self.assertEqual(result["arithmetic_citation"],"auto")
            self.assertEqual(result["table_citation"],"not_applicable")
            a,b=result["results"]
            self.assertEqual(a["answer"],"168 [1]")
            self.assertEqual(b["reason"],"wrong_number")
            self.assertEqual(b["citation"],"N/A")
            self.assertNotIn("168",b["answer"])

    def test_model_source_still_required(self):
        key = upload(fixture(self.text)).json()["document_id"]
        for policy in [{},{"table_citation":"model"}]:
            with patch.object(app,"ollama",return_value={"message":{"content":'{"result":168}'}}):
                data=client.post("/compare",json=dict(question=self.question,document_id=key,**policy)).json()
                self.assertEqual(data["arithmetic_citation"],"model")
                self.assertTrue(all(r["reason"]=="invalid_format" for r in data["results"]))

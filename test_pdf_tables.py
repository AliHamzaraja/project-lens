"""Regression coverage for geometry, citations and model-independent lookup."""
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject

import app
import pdf_tables
from pdf_search import Document
from test_pdf import client, fixture, upload


def grid_pdf(header, rows):
    writer = PdfWriter()
    page = writer.add_page(PdfReader(BytesIO(fixture("Lab review"))).pages[0])
    stream = DecodedStreamObject()
    ops = [f"BT /F1 11 Tf {50+160*j} {700-i*24} Td ({value}) Tj ET"
           for i, line in enumerate([header, *rows]) for j, value in enumerate(line)]
    stream.set_data("\n".join(ops).encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


class TableTests(TestCase):
    data = grid_pdf(["Retest status","East","West"],
                    [["Selected","24","36"],["Still unresolved","6","9"]])
    question = "How many West retests remained unresolved?"

    def test_ask_count(self):
        key = upload(self.data).json()["document_id"]
        body = {"document_id":key,"question":self.question}
        with patch.object(app, "ollama") as chat:
            self.assertEqual(client.post("/ask",json=body).json()["mode"], "search")
            reply = client.post("/ask",json=dict(body,generate=True)).json()
            self.assertEqual(reply["sources"][0]["focus"]["quote"],"9")
            self.assertIn("West",reply["answer"])
            self.assertIn("page 1",reply["answer"])
            chat.assert_not_called()

    def test_swapped_columns_and_new_values(self):
        raw = grid_pdf(["Inventory","Silver","Gold"],
                       [["Available","405","501"],["Returned","87","23"]])
        hits = Document(raw,"random.pdf").search("How many Gold items were returned?")
        self.assertNotIn("focus",hits[0])  # unknown qualifier
        doc = Document(raw,"another.pdf")
        for col,v in [("Gold","23"),("Silver","87")]:
            self.assertEqual(doc.search(f"How many {col} were returned?")[0]["focus"]["quote"],v)

    def test_same_source_wrong_column(self):
        hits = Document(self.data,"x.pdf").search(self.question)
        with patch.object(app,"ollama",side_effect=[
                {"message":{"content":'{"answer":6,"source":1}' }},
                {"message":{"content":'{"answer":6,"source":1}'}}]) as chat:
            r = app.run_model(self.question,hits,app.MODELS[0])
            self.assertEqual(r["mode"],"abstained")
            self.assertEqual(r["retry_reason"],"wrong_cell_value")
            context = chat.call_args_list[0].kwargs["messages"][1]["content"]
            self.assertIn("Still unresolved | East = 6; West = 9",context)
            self.assertNotIn("source extract",context)

    def test_one_digit_recovery(self):
        hits = Document(self.data,"x.pdf").search(self.question)
        with patch.object(app,"ollama",side_effect=[
                {"message":{"content":"9"}},
                {"message":{"content":'{"answer":9,"source":1}'}}]):
            row = app.generate(self.question,hits)
            self.assertEqual(row["mode"],"generated")
            self.assertEqual(row["retry_reason"],"invalid_format")
            self.assertEqual(row["answer"],"9 [1]")

    def test_compare_independent(self):
        key = upload(self.data).json()["document_id"]
        with patch.object(app,"ollama",return_value={"message":{"content":'{"answer":9,"source":1}' }}) as chat:
            result = client.post("/compare",json=dict(document_id=key,question=self.question)).json()
            self.assertEqual(chat.call_count,2)
            self.assertEqual([r["reason"] for r in result["results"]],["cell_verified"]*2)

    def test_ambiguous_and_multi_column(self):
        doc = Document(self.data,"x.pdf")
        for q in ["How many retests remained unresolved?",
                  "How many West and East retests remained unresolved?",
                  "How many more West retests remained unresolved?"]:
            self.assertNotIn("focus",doc.search(q)[0])
        other = {"header":["Retest status","East","West"],"rows":[["Still unresolved","4","5"]]}
        self.assertEqual(pdf_tables.cell_focus(self.question,{**doc.tables,1:[other]}),{})

    def test_dates_do_not_create_extra_headers(self):
        data = grid_pdf(["Phase","A","B"],[[name,"May 1","May 4"] for name in ("Launch","Review","Close")])
        self.assertEqual(len(Document(data,"x.pdf").tables[0]),1)

    def test_misaligned_or_plain(self):
        self.assertEqual(Document(fixture("Status East West Selected 24 36 Still unresolved 6 9"),"x.pdf").tables,{})
        parts = [(x,y,v) for y,values in [(120,["Unit","One","Two"]),
                 (90,["Active","1","2"]),(60,["Closed","3","4"])]
                 for x,v in zip([10,150,300 if y!=60 else 345],values)]
        self.assertEqual(pdf_tables.detect(parts),[])

    def test_response_types(self):
        hits = Document(self.data,"demo.pdf").search(self.question)
        for raw in ['true','{}','9 [1]','{"answer":true,"source":1}',
                    '{"answer":9,"source":"1"}','{"answer":9.0,"source":1}',
                    '{"answer":6,"answer":9,"source":1}',
                    '{"answer":9,"source":1,"extra":2}']:
            self.assertEqual(pdf_tables.check_cell(raw,hits),("invalid_format",None))

    def test_wrong_source(self):
        hits = Document(self.data,"demo.pdf").search(self.question)
        hits.append({"text":"Another page has 9.", "page":2})
        check = pdf_tables.check_cell
        self.assertEqual(check('{"answer":9,"source":2}',hits)[0],"wrong_table_source")
        self.assertEqual(check('{"answer":9,"source":3}',hits)[0],"invalid_source_id")

    def test_zero_and_comma(self):
        raw = grid_pdf(["Stock","Red","Blue"],[["Sold","0","1,234"],["Held","4","8"]])
        doc = Document(raw,"items.pdf")
        for color,value in [("Red",0),("Blue",1234)]:
            hits = doc.search(f"How many {color} were sold?")
            self.assertEqual(pdf_tables.check_cell('{"answer":%d,"source":1}'%value,hits),
                             (None,f"{value} [1]"))

    def test_abstention(self):
        hits = Document(self.data,"demo.pdf").search(self.question)
        with patch.object(app,"ollama",return_value={"message":{"content":'{"answer":0,"source":0}'}}) as chat:
            row = app.run_model(self.question,hits,app.MODELS[0])
            self.assertEqual(chat.call_count,1)
            self.assertEqual(row["reason"],"model_abstained")

    def test_schema_and_retry(self):
        hits = Document(self.data,"demo.pdf").search(self.question)
        with patch.object(app,"ollama",side_effect=[
                {"message":{"content":'{"answer":6,"source":1}'}},
                {"message":{"content":'{"answer":9,"source":1}'}}]) as chat:
            row = app.run_model(self.question,hits,app.MODELS[0])
            self.assertEqual(row["answer"],"9 [1]")
            self.assertEqual(row["retry_reason"],"wrong_cell_value")
            self.assertEqual(row["reason"],"cell_verified")
            for call in chat.call_args_list:
                schema = call.kwargs["format"]
                self.assertEqual(schema["properties"]["answer"],{"type":"integer","minimum":0})
                self.assertNotIn("9",call.kwargs["messages"][0]["content"])
                self.assertNotIn("Still unresolved 6 9",call.kwargs["messages"][1]["content"])

    def test_auto_independent_answers(self):
        key = upload(self.data).json()["document_id"]
        def respond(endpoint, **kw):
            self.assertEqual(kw["format"]["required"],["answer"])
            self.assertEqual(kw["format"]["properties"],{"answer":{"type":"integer","minimum":-1}})
            self.assertNotIn("9",kw["messages"][0]["content"])
            raw = '{"answer":9}' if kw["model"] == app.MODELS[0] else '{"answer":6}'
            return {"message":{"content":raw}}
        with patch.object(app,"ollama",side_effect=respond) as chat:
            response = client.post("/compare",json=dict(question=self.question,
                document_id=key,table_citation="auto")).json()
            self.assertEqual(chat.call_count,3)
            self.assertEqual(response["table_citation"],"auto")
            a,b = response["results"]
            self.assertEqual(a["answer"],"9 [1]")
            self.assertIn("Auto-cited",a["citation"])
            self.assertEqual(b["reason"],"wrong_cell_value")
            self.assertEqual(b["citation"],"N/A")
            self.assertNotIn("[1]",b["answer"])

    def test_auto_zero_and_abstain(self):
        raw = grid_pdf(["Stock","Red","Blue"],[["Sold","0","1,234"],["Held","4","8"]])
        hits = Document(raw,"counts.pdf").search("How many Red were sold?")
        for text, expected in [('{"answer":0}',(None,"0 [1]")),
                               ('{"answer":-1}',("model_abstained",None)),
                               ('{"answer":false}',("invalid_format",None)),
                               ('{"answer":0,"source":1}',("invalid_format",None))]:
            self.assertEqual(pdf_tables.check_cell(text,hits,True),expected)
        hits[0]["tables"] = []
        self.assertEqual(pdf_tables.check_cell('{"answer":0}',hits,True),("wrong_table_source",None))

    def test_citation_mode_contract(self):
        key = upload(self.data).json()["document_id"]
        body = dict(question=self.question,document_id=key)
        self.assertEqual(client.post("/compare",json=dict(body,table_citation="invalid")).status_code,422)
        with patch.object(app,"ollama",return_value={"message":{"content":'{"answer":9,"source":1}'}}):
            for policy in [{},{"table_citation":"model"}]:
                result = client.post("/compare",json=dict(body,**policy)).json()
                self.assertEqual(result["table_citation"],"model")
                self.assertIn("Model cited",result["results"][0]["citation"])

    def test_auto_skips_ambiguous(self):
        key = upload(self.data).json()["document_id"]
        with patch.object(app,"ollama",return_value={"message":{"content":"UNKNOWN"}}) as chat:
            result = client.post("/compare",json=dict(question="How many retests remained unresolved?",
                document_id=key,table_citation="auto")).json()
            self.assertEqual(result["table_citation"],"not_applicable")
            self.assertNotIn("format",chat.call_args.kwargs)

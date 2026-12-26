import unittest
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app
import pdf_search as pdf

client = TestClient(app.app)


def fixture(*pages, encrypted=False):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
                                 NameObject('/Subtype'): NameObject('/Type1'),
                                 NameObject('/BaseFont'): NameObject('/Helvetica')})
        page[NameObject('/Resources')] = DictionaryObject({
            NameObject('/Font'): DictionaryObject({NameObject('/F1'): font})})
        stream = DecodedStreamObject()
        stream.set_data(f'BT /F1 12 Tf 50 700 Td ({text}) Tj ET'.encode())
        page[NameObject('/Contents')] = writer._add_object(stream)
    if encrypted:
        writer.encrypt("demo")
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def upload(raw):
    return client.post('/documents', files={'file': ('demo.pdf', raw, 'application/pdf')})


class PdfTests(unittest.TestCase):
    def setUp(self):
        pdf._cache.clear()

    def test_chunk_overlap(self):
        chunks = list(pdf.split_page(" ".join(map(str, range(330)))))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].split()[-30:], chunks[1].split()[:30])

    def test_pages_and_removal(self):
        data = upload(fixture("River traffic", "", "Orchards grow apples")).json()
        self.assertEqual((data["pages"], data["chunks"], data["skipped"]), (3,2,[2]))
        q = dict(document_id=data['document_id'], question='Which orchards grow apples?')
        self.assertEqual(client.post('/ask', json=q).json()['sources'][0]['page'], 3)
        client.delete('/documents/'+data['document_id'])
        self.assertEqual(client.post('/ask', json=q).status_code, 404)

    def test_validation(self):
        for raw in [b'not pdf', b'%PDF-invalid', fixture(""), fixture("text",encrypted=True)]:
            self.assertEqual(upload(raw).status_code, 422)
        with patch.object(pdf,'MAX_BYTES',10):
            self.assertEqual(upload(fixture("text")).status_code, 413)

    def test_isolation(self):
        first = upload(fixture('Apricots grow in orchards')).json()
        upload(fixture('Tigers live in forests'))
        for question in ['Tigers','How many fewer mistakes did ConvNeXt-Tiny make compared to EfficientNetV2-S?']:
            result=client.post('/ask',json=dict(question=question,generate=True,document_id=first['document_id'])).json()
            self.assertEqual(result['mode'],'abstained')

    @patch('app.ollama')
    def test_citation(self, mock):
        data=upload(fixture('River traffic','Orchards grow apples')).json()
        mock.return_value={'message':{'content':'Apples [1]'}}
        q=dict(question='Which orchards grow apples?',generate=True,document_id=data['document_id'])
        result=client.post('/ask',json=q).json()
        self.assertEqual(result['mode'],'generated')
        self.assertEqual(result['sources'][0]['page'],2)
        self.assertNotIn('River traffic',str(mock.call_args))

    def test_dense(self):
        def embed(texts):
            return app.np.ones((len(texts),2))
        with patch.object(app,'DENSE','demo'), patch.object(app,'embed',side_effect=embed):
            doc=upload(fixture("Winter wheat")).json()
            result=client.post('/ask',json=dict(question='wheat',document_id=doc['document_id'])).json()
            self.assertEqual(result['sources'][0]['page'],1)

    @patch('app.ollama')
    def test_exact_heading(self, mock):
        text = ("Background details.\nWhat changed in December\n"
                "On December 15, shipments paused. [4]\n"
                "On December 24, new controls were proposed. [5]\n"
                "What would change the assessment\nMore evidence is needed.")
        data = upload(fixture("Overview", "Details", text)).json()
        for question in ("What changed in December", "what changed in december?"):
            q = dict(question=question, generate=True, document_id=data["document_id"])
            result = client.post("/ask", json=q).json()
            self.assertEqual(result["mode"], "extractive")
            self.assertEqual(result["sources"][0]["page"], 3)
            for term in ("December 15", "December 24", "[1]", "PDF ref. 4"):
                self.assertIn(term, result["answer"])
            self.assertNotIn("assessment", result["answer"])
        mock.assert_not_called()

    @patch('app.ollama')
    def test_related_but_unsupported(self, mock):
        data = upload(fixture("December shipments paused. [4]")).json()
        mock.return_value = {"message": {"content": "UNKNOWN"}}
        q = dict(question="What was December revenue?", generate=True, document_id=data["document_id"])
        result = client.post("/ask", json=q).json()
        self.assertEqual(result["mode"], "abstained")
        self.assertIn("couldn't confirm", result["answer"])
        self.assertNotIn("[4]", str(mock.call_args))
        self.assertIn("[4]", result["sources"][0]["text"])

    @patch('app.ollama')
    def test_short_heading(self, mock):
        data = upload(fixture("Business report\nThe export investigation\n"
                              "Authorities reviewed the export compliance procedures. [1]\n"
                              "Other issues\nA separate topic begins here.")).json()
        query = dict(question="export investigation?", generate=True, document_id=data["document_id"])
        result = client.post("/ask", json=query).json()
        self.assertIn("Authorities reviewed", result["answer"])
        self.assertNotIn("Business report", result["answer"])
        self.assertNotIn("Other issues", result["answer"])
        mock.assert_not_called()

    @patch('app.ollama')
    def test_pdf_retry_keeps_raw_text_in_sources_only(self, mock):
        data = upload(fixture("Orchards grow apples and pears in spring.")).json()
        mock.side_effect = [{"message": {"content": "Apples [9]"}},
                            {"message": {"content": '{"source":"1"}'}}]
        query = dict(question="Which fruit grows in orchards?", generate=True, document_id=data["document_id"])
        result = client.post("/ask", json=query).json()
        self.assertEqual(result["mode"], "source_only")
        self.assertIn("apples", result["sources"][0]["text"])
        self.assertNotIn("apples", result["answer"])

    @patch('app.ollama')
    def test_pdf_role_quote(self, mock):
        data = upload(fixture("The board welcomed CEO Taylor Reed today.")).json()
        q = dict(question="Who is CEO?", generate=True, document_id=data["document_id"])
        for quote, expected in [("CEO Taylor Reed", "extractive"), ("CEO Taylor Red", "source_only"),
                                ("CEO Taylor Ree", "source_only"), ("", "source_only")]:
            mock.side_effect = [{"message":{"content":"Taylor Reed"}},
                {"message":{"content":app.json.dumps(dict(source="1", quote=quote))}}]
            result = client.post("/ask", json=q).json()
            self.assertEqual(result["mode"], expected)
            if expected == "extractive":
                self.assertIn("CEO Taylor Reed",result["answer"])
                self.assertIn("[1] (page 1)",result["answer"])

    @patch("app.ollama")
    def test_model_per_request(self, mock):
        doc = upload(fixture("Orchards grow apples.")).json()
        for model in ("llama3.2:3b", "qwen2.5:7b", None):
            for use_pdf in (True, False):
                mock.reset_mock()
                mock.side_effect = [{"message":{"content":"No citation"}},
                                    {"message":{"content":'{"source":"0"}'}}]
                q = dict(question="orchards" if use_pdf else "JSON parsing",
                         generate=True, chat_model=model,
                         document_id=doc["document_id"] if use_pdf else None)
                result = client.post("/ask", json=q).json()
                self.assertEqual(result["chat_model"], model or app.CHAT)
                self.assertEqual([c.kwargs["model"] for c in mock.call_args_list],
                                 [model or app.CHAT]*2)

    @patch("app.ollama")
    def test_model_controls(self, mock):
        q = dict(question="JSON parsing", chat_model="unknown", generate=True)
        self.assertEqual(client.post("/ask",json=q).status_code,422)
        q.update(chat_model="qwen2.5:7b",generate=False)
        self.assertNotIn("chat_model",client.post("/ask",json=q).json())
        mock.assert_not_called()

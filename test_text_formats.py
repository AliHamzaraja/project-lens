from io import BytesIO
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import app
import pdf_search
from document_store import Library
from test_pdf import client, fixture
import text_formats


def word(xml=None):
    out = BytesIO()
    with ZipFile(out, 'w') as z:
        z.writestr('[Content_Types].xml', '<Types/>')
        z.writestr('word/document.xml', xml or """<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:body><w:p><w:r><w:t>Mar</w:t></w:r><w:r><w:t>ina manages the project.</w:t></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Budget</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>$600</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>""")
    return out.getvalue()


class FormatTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(app, "LIBRARY", None))
        self.enterContext(patch.object(pdf_search, "_cache", {}))

    def send(self, name, raw):
        return client.post('/documents', files={'file': (name, raw, 'application/octet-stream')})

    def add(self, name, raw):
        r = self.send(name, raw)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()['document_id']

    def test_markdown_citation(self):
        key = self.add('notes.MD', b'# First\nMarketing\n## Scheduling\nConcerts begin June 15.')
        data = client.post('/ask', json=dict(document_id=key, question='When do concerts begin?', generate=False)).json()
        self.assertEqual(data['sources'][0]['section'], 2)
        self.assertEqual(client.get(f'/documents/{key}/sections/2').json()['text'], '## Scheduling\nConcerts begin June 15.')
        self.assertEqual(client.get(f'/documents/{key}/sections/3').status_code, 404)
        summary = client.post('/summary', json=dict(document_id=key)).json()
        self.assertTrue(summary['sectioned'])
        self.assertEqual({i['page'] for i in summary['items']}, {1, 2})

    def test_utf8(self):
        key = self.add('team.txt', '\ufeffJosé García manages scheduling.'.encode())
        self.assertEqual(app.active_pdf(key).page_lines[1], ['José García manages scheduling.'])

    def test_word(self):
        doc = app.active_pdf(self.add("plan.docx", word()))
        self.assertEqual(doc.page_lines[1], ['Marina manages the project.', 'Budget\t$600'])

    def test_invalid(self):
        for name, raw in [('bad.txt', b'\xff'), ('empty.md', b'  '), ('wrong.txt', b'hello\x00'),
                          ('wrong.docx', b'not a zip'), ('bad.docx', word('<broken>')),
                          ('bad.docx', word('<!DOCTYPE x><x/>')), ('pdf.md', fixture('note'))]:
            with self.subTest(name=name):
                self.assertEqual(self.send(name, raw).status_code, 422)

    def test_long(self):
        self.assertEqual(len(text_formats.sections(b'x '*3000, 'long.txt')), 2)
        self.assertEqual(self.send('long.txt', b'x'*400001).status_code, 413)

    def test_persistence_and_mixed_sources(self):
        self.enterContext(patch.object(app, 'LIBRARY', Library(self.enterContext(TemporaryDirectory()))))
        raw = word()
        first = self.add('plan.docx', raw)
        second = self.add('schedule.pdf', fixture('The project runs until June.'))
        pdf_search._cache.clear()
        response = client.get(f'/documents/{first}/file')
        self.assertEqual(response.content, raw)
        self.assertEqual(response.headers['content-type'], text_formats.MIME['.docx'])
        data = client.post('/ask', json=dict(document_ids=[first, second], question='project', generate=False)).json()
        self.assertEqual({s['title'] for s in data['sources']}, {'plan.docx · Section 1', 'schedule.pdf · Page 1'})
        self.assertEqual(client.get(f'/documents/{second}/sections/1').status_code, 404)

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import app
import pdf_search
from document_store import Library
from test_pdf import client, fixture, upload


class LibraryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = root / 'library'
        self.vectors = str(root / 'vectors')
        self.enterContext(patch.object(app, 'LIBRARY', Library(self.folder, self.vectors)))
        self.enterContext(patch.object(app, 'DENSE', None))
        self.enterContext(patch.dict(os.environ, CHROMA_DIR=self.vectors))
        self.enterContext(patch.object(pdf_search, '_cache', {}))
        self.raw = fixture('River traffic', 'Orchards grow apples')

    def saved(self):
        return client.get('/documents').json()['documents']

    def test_restart_and_page(self):
        key = upload(self.raw).json()['document_id']
        pdf_search._cache.clear()
        app.LIBRARY = Library(self.folder, self.vectors)
        self.assertEqual(self.saved()[0]['pages'], 2)
        self.assertEqual(client.get('/documents/'+key+'/file').content, self.raw)
        q = dict(document_id=key, question='Which orchards grow apples?', generate=False)
        self.assertEqual(client.post('/ask', json=q).json()['sources'][0]['page'], 2)

    def test_duplicate_renamed_and_changed_contents(self):
        a = upload(self.raw).json()
        b = client.post('/documents', files={'file': ('renamed.pdf', self.raw)}).json()
        self.assertTrue(b['duplicate'])
        self.assertEqual(a['document_id'], b['document_id'])
        self.assertEqual(a['uploaded_at'], b['uploaded_at'])
        self.assertNotEqual(upload(fixture('Changed contents')).json()['document_id'], a['document_id'])
        self.assertEqual(len(self.saved()), 2)

    def test_bad_upload(self):
        self.assertEqual(upload(b'invalid').status_code, 422)
        self.assertEqual(self.saved(), [])

    def test_eviction_and_deletion(self):
        keys = [upload(fixture('Record number '+str(i))).json()['document_id'] for i in range(6)]
        self.assertEqual(len(self.saved()), 6)
        self.assertEqual(app.active_pdf(keys[0]).name, 'demo.pdf')
        self.assertEqual(client.delete('/documents/'+keys[0]).status_code, 200)
        self.assertEqual(client.get('/documents/'+keys[0]+'/file').status_code, 404)
        q = dict(document_id=keys[0], question='Record number?')
        for path in ['/ask', '/compare']:
            self.assertEqual(client.post(path,json=q).status_code, 404)
        self.assertEqual(len(self.saved()), 5)

    def test_vector_reuse_and_delete(self):
        def embed(texts):
            return np.ones((len(texts), 3))
        with patch.object(app,'DENSE','example'), patch.object(app,'embed',side_effect=embed) as fn:
            key = upload(self.raw).json()['document_id']
            pdf_search._cache.clear()
            self.assertEqual(app.active_pdf(key).vector_cache, 'reused')
            self.assertEqual(fn.call_count, 1)
            other = fixture('Another file')
            upload(other)
            self.assertEqual(client.delete('/documents/'+key).status_code, 200)
            self.assertEqual(upload(other).json()['vector_cache'], 'reused')
            self.assertEqual(upload(self.raw).json()['vector_cache'], 'saved')

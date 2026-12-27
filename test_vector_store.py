import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import app
import pdf_search
import vector_store
from test_pdf import client, fixture, upload


class VectorTests(unittest.TestCase):
    def test_restart(self):
        script = """
import sys, vector_store
def encode():
    assert sys.argv[2] == "saved", "second process unexpectedly embedded the PDF"
    return [[1,0],[0,1]]
vectors, status, _ = vector_store.load_or_embed(sys.argv[1], 'demo', b'pdf',
    [(1,'first'),(2,'second')], encode)
assert status == sys.argv[2] and vectors.tolist() == [[1,0],[0,1]]
"""
        with tempfile.TemporaryDirectory() as path:
            for status in ('saved', 'reused'):
                subprocess.run([sys.executable, '-c', script, path, status], check=True, timeout=60)

    def test_upload_reuse_isolation_and_removal(self):
        raw = fixture('River traffic', 'Orchards grow apples')
        def embed(texts):
            return np.array([[0,1] if 'apples' in t else [1,0] for t in texts])

        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, CHROMA_DIR=path), \
             patch.object(app, 'DENSE', 'model-a'), patch.object(app, 'embed', side_effect=embed) as fn, \
             patch.object(pdf_search, '_cache', {}):
            first = upload(raw).json()
            self.assertEqual(first['vector_cache'], 'saved')
            second = upload(raw).json()
            self.assertEqual(second['vector_cache'], 'reused')
            self.assertEqual(fn.call_count, 1)
            client.delete('/documents/' + first['document_id'])
            q = dict(document_id=second['document_id'], question='Which orchards grow apples?', generate=False)
            source = client.post('/ask', json=q).json()['sources'][0]
            self.assertEqual((source['page'], source['method']), (2, 'hybrid'))
            self.assertEqual(fn.call_count, 2)
            with patch.object(app, 'DENSE', 'model-b'):
                self.assertEqual(upload(raw).json()['vector_cache'], 'saved')
            self.assertEqual(upload(fixture('Other passage')).json()['vector_cache'], 'saved')
            self.assertEqual(client.delete('/documents/' + second['document_id']).status_code, 200)
            self.assertEqual(upload(raw).json()['vector_cache'], 'saved')

    def test_no_embeddings(self):
        with patch.dict(os.environ, CHROMA_DIR='unused'), patch.object(app, 'DENSE', None), \
             patch.object(vector_store, '_client') as store:
            self.assertEqual(upload(fixture('River traffic')).json()['vector_cache'], 'off')
            store.assert_not_called()

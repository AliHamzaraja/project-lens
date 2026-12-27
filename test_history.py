import tempfile
import unittest
from unittest.mock import patch
import app
from document_store import Library
from test_pdf import client, fixture, upload


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(app, "LIBRARY", Library(self.folder)))
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(app.pdf_search, "_cache", {}))
        self.key = upload(fixture("Apples grow in orchards")).json()["document_id"]
        self.other = upload(fixture("Plums grow on trees")).json()["document_id"]
        self.base = "/documents/" + self.key
        self.path = self.base + "/comparisons"
        self.second = "/documents/" + self.other + "/comparisons"

    def test_restore_and_rate(self):
        with patch.object(app, "run_model", side_effect=lambda q,h,m,a:dict(model=m,answer="orchards [1]",mode="generated",seconds=1)):
            data = client.post("/compare", json=dict(question="Where do apples grow?",document_id=self.key)).json()
        entry = "/" + str(data["history_id"])
        rating = dict(model=data["results"][0]["model"],rating="Correct")
        self.assertEqual(client.patch(self.second+entry,json=rating).status_code,404)
        self.assertEqual(client.patch(self.path+entry,json=rating).status_code,200)
        app.LIBRARY = Library(self.folder)
        restored = client.get(self.path).json()[0]
        self.assertEqual(restored["results"][0]["rating"],"Correct")
        self.assertEqual(restored["sources"],data["sources"])
        self.assertEqual(client.get(self.second).json(),[])

    def test_clear_and_delete(self):
        for key in [self.key,self.other]:
            client.post("/compare",json=dict(document_id=key,question="Where are submarines?"))
        self.assertEqual(len(client.get(self.path).json()),1)
        client.delete(self.path)
        self.assertEqual(client.get(self.path).json(),[])
        self.assertEqual(client.get(self.base+"/file").status_code,200)
        self.assertEqual(len(client.get(self.second).json()),1)
        client.delete("/documents/"+self.other)
        with app.LIBRARY.database() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM comparisons").fetchone()[0],0)

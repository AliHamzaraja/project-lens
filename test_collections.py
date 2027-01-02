from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import app
import pdf_search
from document_store import Library
from document_type import classify
from test_pdf import client


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(app, "LIBRARY", Library(self.folder)))
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(pdf_search, "_cache", {}))
        self.key = client.post("/documents", files={"file": ("story.md",
            b"# Garden\nVolunteer orientation is on April 18, 2027.\n## Opening\nThe garden opens on May 9, 2027.")}).json()["document_id"]
        self.payload = dict(name=" Garden ", document_ids=[self.key, self.key])

    def test_persistence_and_delete(self):
        row = client.post("/collections", json=self.payload).json()
        self.assertEqual(row["document_ids"], [self.key])
        self.assertEqual(Library(self.folder).collections(), [row])
        url = f"/collections/{row['id']}"
        other = client.post("/documents", files={"file": ("info.txt", b"New project details.")}).json()["document_id"]
        changed = client.put(url, json=dict(name="New", document_ids=[other])).json()
        self.assertEqual(changed["document_ids"], [other])
        self.assertEqual(client.get("/collections").json()[0]["name"], "New")
        self.assertEqual(client.delete(url).status_code, 200)
        self.assertEqual(client.get("/collections").json(), [])
        self.assertEqual(len(client.get("/documents").json()["documents"]), 2)

    def test_missing_and_duplicate(self):
        row = client.post("/collections", json=self.payload).json()
        self.assertEqual(client.post("/collections", json=dict(self.payload, name="garden")).status_code, 409)
        self.assertEqual(client.post("/collections", json=dict(self.payload, name=" ")).status_code, 422)
        response = client.put(f"/collections/{row['id']}", json=dict(name="Lost", document_ids=["missing"]))
        self.assertEqual(response.status_code, 404)
        self.assertEqual(client.get("/collections").json(), [row])

    def test_file_removal(self):
        client.post("/collections", json=self.payload)
        client.delete("/documents/" + self.key)
        self.assertEqual(client.get("/collections").json()[0]["document_ids"], [])

    def test_heading_display_and_types(self):
        summary = client.post("/summary", json=dict(document_id=self.key)).json()
        self.assertEqual(summary["items"][1]["page"], 2)
        self.assertTrue(summary["items"][1]["text"].startswith("Opening — The garden"))
        self.assertTrue(client.get(f"/documents/{self.key}/sections/2").json()["text"].startswith("## Opening"))
        self.assertEqual(client.get("/documents").json()["documents"][0]["document_type"], "Schedule")
        self.assertEqual(classify([(1, "Site inspection. The inspector found a leak.")]), "Inspection notes")
        self.assertEqual(classify([(1, "We ordered tables. Approved budget $300.")]), "Order")
        self.assertEqual(classify([(1, "Approved budget $300.")]), "Other")

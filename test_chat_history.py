import tempfile
import unittest
from unittest.mock import patch

import app
from document_store import Library
from test_pdf import client, fixture, upload


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(app, "LIBRARY", Library(self.folder)))
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(app.pdf_search, "_cache", {}))
        self.a, self.b = [upload(fixture(t)).json()["document_id"] for t in
                          ("Ava Lane managed the store.", "Ben Jones managed the shop.")]
        self.path = "/documents/" + self.a + "/chats"
        self.query = dict(question="Who managed the store?", original="Who managed the store?",
                          document_id=self.a)

    def send(self, **changes):
        response = client.post("/chat", json={**self.query, **changes})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_reopen_with_context(self):
        with patch.object(app, "answer_with_model", return_value=dict(
                mode="generated", answer="Ava Lane [1]", chat_model="qwen2.5:7b",
                sources=[dict(text="Ava Lane managed the store.", page=1)])):
            first = self.send(generate=True)
        second = self.send(chat_id=first["chat"]["id"], original="What was her role?",
                           question="What was Ava Lane’s role?")
        app.LIBRARY = Library(self.folder)
        response = client.get(self.path)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json()["turns"], [first["turn"], second["turn"]])
        self.assertTrue(second["turn"]["data"]["sources"])

    def test_group_selection_and_cascade(self):
        self.send(document_id=None, document_ids=[self.b,self.a])
        self.send()
        group = self.path.replace(self.a, self.a+"~"+self.b)
        self.assertEqual(len(client.get(group).json()["turns"]), 1)
        self.assertEqual(len(client.get(self.path).json()["chats"]), 1)
        client.delete("/documents/"+self.b)
        with app.LIBRARY.database() as db:
            for table in ("chats","chat_turns"):
                self.assertEqual(db.execute("SELECT count(*) FROM "+table).fetchone()[0], 1)
        self.assertEqual(len(client.get(self.path).json()["turns"]), 1)

    def test_threads_and_isolation(self):
        first = self.send()["chat"]["id"]
        latest = self.send()["chat"]["id"]
        self.assertEqual(client.get(self.path).json()["active"], latest)
        self.assertEqual(client.get(self.path+"?chat_id="+str(first)).json()["active"], first)
        other = self.path.replace(self.a, self.b)
        self.assertEqual(client.get(other+"?chat_id="+str(first)).status_code,404)
        self.assertEqual(client.delete(other+"/"+str(first)).status_code,404)
        bad = dict(self.query, document_id=self.b, chat_id=first)
        self.assertEqual(client.post("/chat",json=bad).status_code,404)
        self.assertEqual(client.delete(self.path+"/"+str(latest)).json()["active"],first)
        self.assertEqual(client.delete(self.path+"/"+str(first)).json()["turns"], [])
        self.assertEqual(client.get("/documents/"+self.a+"/file").status_code,200)

    def test_stateless_and_disabled(self):
        self.assertEqual(client.post("/ask",json=self.query).status_code,200)
        self.assertFalse(client.get(self.path).json()["chats"])
        with patch.object(app,"LIBRARY",None):
            self.assertEqual(client.post("/chat",json=self.query).status_code,404)

    def test_rename_scope_validation_and_restart(self):
        first = self.send()
        path = self.path + "/" + str(first["chat"]["id"])
        for title in ("   ", "x"*91):
            self.assertEqual(client.patch(path, json={"title":title}).status_code, 422)
        self.assertEqual(client.patch(path.replace(self.a,self.b), json={"title":"Other"}).status_code,404)
        self.assertEqual(client.patch(path, json={"title":"  Staff  changes "}).status_code,200)
        app.LIBRARY = Library(self.folder)
        data = client.get(self.path).json()
        self.assertEqual(data["chats"][0]["title"], "Staff changes")
        self.assertEqual(data["turns"], [first["turn"]])

    def test_search_fields_and_selection(self):
        with patch.object(app, "answer_with_model", return_value=dict(
                mode="generated", answer="Straße 100% [1]", chat_model="mock",
                sources=[dict(text="Hidden passage", page=1)])):
            chat = self.send(generate=True, original="Who was in charge?")["chat"]["id"]
        client.patch(self.path+"/"+str(chat), json={"title":"Staff"})
        self.send(question="Separate thread", original="Separate thread")
        def find(q, path=self.path):
            response = client.post(path+"/search", json={"query":q})
            self.assertEqual(response.headers["cache-control"], "no-store")
            return [row["id"] for row in response.json()]
        for term in ("STAFF", "in charge", "managed the store", "strasse", "100%"):
            self.assertEqual(find(term), [chat])
        for term in ("Hidden passage", "mock", "100_", "missing"):
            self.assertEqual(find(term), [])
        self.assertEqual(find("Staff",self.path.replace(self.a,self.b)), [])
        for query in (" ", "a"*201):
            self.assertEqual(client.post(self.path+"/search",json={"query":query}).status_code,422)

    def test_search_group_order_and_deletion(self):
        group = self.path.replace(self.a, self.b+"~"+self.a)
        chat = self.send(document_id=None,document_ids=[self.a,self.b])["chat"]["id"]
        def find(path):
            return client.post(path+"/search",json={"query":"managed"}).json()
        self.assertEqual(find(self.path), [])
        self.assertEqual(find(group)[0]["id"],chat)
        client.delete(group+"/"+str(chat))
        self.assertEqual(find(group), [])

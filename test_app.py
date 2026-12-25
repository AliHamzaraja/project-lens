import unittest
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
import app

client = TestClient(app.app)
cases = [
    ("Why did JSON parsing failures decrease?", "JSON parsing"),
    ("What if evidence was missing?", "Missing evidence"),
    ("What was the QLoRA validation loss checkpoint?", "Training and inference"),
    ("Which model made fewer false alarms?", "False alarms"),
    ("What was deepfake test accuracy?", "Test accuracy"),
    ("What did Grad-CAM reveal?", "Transfer learning"),
    ("Did neighbors improve trajectory prediction?", "Neighbors"),
    ("What was the average displacement error?", "Forecast errors"),
    ("How many LSTM training runs?", "Experiment"),
    ("How did PySpark runtime scale?", "PySpark runtime"),
    ("How many association rules were found?", "Association rules"),
    ("What were Instacart records?", "Instacart records")]


class LensTests(unittest.TestCase):
    def test_retrieval(self):
        for question, label in cases:
            with self.subTest(question=question):
                self.assertTrue(app.search(question)[0]["title"].endswith(label))

    def test_unknown(self):
        for question in ["Who won the world cup?", "What is the capital of Spain?"]:
            self.assertEqual(app.search(question), [])

    def test_web(self):
        self.assertIn("Project Lens",client.get("/").text)
        self.assertEqual(client.post("/ask",json={"question":"   "}).status_code,422)
        self.assertEqual(client.post("/ask",json={"question":"JSON parsing"}).json()["mode"],"search")

    @patch("app.ollama")
    def test_generation(self, mock):
        for answer, mode in [("8 to 3 [1]", "generated"), ("8 to 3 [99]", "abstained"),
                             ("No source", "abstained"), ("UNKNOWN", "abstained")]:
            mock.return_value = {"message":{"content":answer}}
            self.assertEqual(app.ask(app.Query(question="JSON parsing",generate=True))["mode"],mode)

    @patch("app.ollama", side_effect=httpx.ConnectError("offline"))
    def test_offline(self, mock):
        self.assertEqual(app.ask(app.Query(question="JSON parsing",generate=True))["mode"], "offline")

    @patch("app.dense_index", app.np.ones((12,2)))
    @patch("app.embed",return_value=app.np.ones((1,2)))
    def test_hybrid(self,mock):
        self.assertIn("JSON parsing",app.search("JSON parsing")[0]["title"])

    @patch("app.ollama")
    def test_comparison(self,mock):
        q="How many fewer mistakes did ConvNeXt-Tiny make compared to EfficientNetV2-S?"
        mock.return_value={"message":{"content":"692 fewer errors [1]. The answer is 17."}}
        data=client.post("/ask",json={"question":q,"generate":True}).json()
        self.assertEqual(data["mode"], "calculated")
        self.assertIn("692 fewer mistakes", data["answer"])
        self.assertIn("770 vs. 1,462", data["answer"])
        self.assertIn("[1]", data["answer"])
        mock.assert_not_called()
        mock.return_value={"message":{"content":"UNKNOWN"}}
        for question in ["How much money did the Llama training project cost?",q.replace("ConvNeXt-Tiny","Other")]:
            self.assertEqual(app.ask(app.Query(question=question,generate=True))["mode"],"abstained")

    @patch("app.ollama")
    def test_retry(self,mock):
        mock.side_effect=[{"message":{"content":reply}} for reply in ["8 to 3",'{"source":"1"}']]
        data=app.ask(app.Query(question="JSON parsing",generate=True))
        self.assertEqual(data["attempts"],2)

    def test_component_counts(self):
        for kind, gap in [("false positives",675),("missed fakes",17),("errors",692)]:
            data=app.error_comparison(f"How many fewer {kind} did ConvNeXt-Tiny make than EfficientNetV2-S?")
            self.assertIn(f"{gap} fewer",data["answer"])

    def test_other_splits(self):
        self.assertIsNone(app.error_comparison("How many validation errors for ConvNeXt-Tiny vs EfficientNetV2-S?"))

    @patch.dict(app.MATRICES, {"ConvNeXt-Tiny":[[5411,81],[690,4723]]})
    def test_recalculates(self):
        data=app.error_comparison("Difference in errors for EfficientNetV2-S versus ConvNeXt-Tiny?")
        self.assertIn("691 fewer", data["answer"])

    @patch("app.ollama")
    def test_citation_recovery(self, mock):
        hits = [{"text":"First note."},{"text":"Second note."}]
        for key in ["2","0","99",None]:
            mock.side_effect=[{"message":{"content":"Unverified [9]"}},
                              {"message":{"content":app.json.dumps({"source":key})}}]
            result=app.generate("Question?",hits)
            self.assertNotIn("Unverified",result["answer"])
            if key=="2":
                self.assertEqual(result["answer"],"From the project notes [2]: Second note.")
            else:
                self.assertEqual(result["mode"],"abstained")

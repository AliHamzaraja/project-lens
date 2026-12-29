import unittest
from unittest.mock import patch

import app
import benchmark
from test_group_reliability import passage, reply


class AppointmentCitations(unittest.TestCase):
    def setUp(self):
        self.q = "Who became permanent editor?"
        self.hits = [passage("West", "Maya Bell was a candidate for permanent editor."),
                     passage("West", "Lena Park became permanent editor.")]

    def test_single_and_grouped_cases(self):
        data = benchmark.load_suite("hard")
        for n, labels, old, expected in [
            (5, ["Harbor5","Harbor6"], "[1]", 2),
            (18, ["Harbor5","River5","Harbor6","River6"], "[1][3]", 3)
        ]:
            hits = [passage(k[:-1], data["pages"][k[:-1]][int(k[-1])-1]) for k in labels]
            if n == 5:
                for hit in hits:
                    hit.pop("document_id")
                    hit.pop("filename")
            q = data["cases"][n-1][1]
            with patch.object(app, "ollama", side_effect=[
                    reply("Priya Das " + old), reply(f"Priya Das [{expected}].")]) as chat:
                result = app.generate(q, hits)
            self.assertEqual(result["mode"], "generated")
            self.assertEqual(result["retry_reason"], "appointment_citation")
            self.assertEqual(result["sources"], hits)
            prompt = chat.call_args.kwargs["messages"][1]["content"]
            self.assertIn(f"[{expected}]", prompt)
            self.assertNotIn("Ian Ward for the permanent role", prompt)

    def test_bad_retry(self):
        for answer in ("Lena Park [1].", "Lena Park [2][1].", "Maya Bell [2].", "UNKNOWN"):
            with patch.object(app, "ollama", side_effect=[reply("Lena Park [1]"), reply(answer)]):
                self.assertEqual(app.generate(self.q, self.hits)["mode"], "abstained")

    def test_valid_citation_left_alone(self):
        with patch.object(app, "ollama", return_value=reply("Lena Park [2].")) as chat:
            self.assertEqual(app.generate(self.q, self.hits)["attempts"], 1)
            chat.assert_called_once()

    def test_ambiguous_or_unrelated(self):
        for extra in [passage("West", "Lena Park became permanent chair."),
                      passage("West", "Lena Park was not appointed permanent editor."),
                      passage("East", "Lena Park became permanent editor.")]:
            hits = [self.hits[0], extra]
            if "chair" in extra["text"]:
                hits.append(self.hits[1])
            with patch.object(app, "ollama", return_value=reply("Lena Park [1].")) as chat:
                app.generate(self.q, hits)
                chat.assert_called_once()

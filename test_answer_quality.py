import json
import unittest
from unittest.mock import patch

import app
from pdf_search import evidence_span


class AnswerQualityTests(unittest.TestCase):
    schedule = ("Earliest release date December 15, 2026 303 million Date passed "
                "January 5, 2027 303 million Scheduled January 19, 2027 353 million Scheduled "
                "February 2, 2027 353 million Scheduled")
    question = "When can existing shareholders sell more shares?"
    roles = "What is the difference between the interim and reinstated CEO?"
    hits = [{"page": 1, "text": "Lee became interim CEO. The board met."},
            {"page": 2, "text": "Pat was reinstated as CEO."}]

    def run_reply(self, question, hits, answer, quote=None):
        replies = [{"message": {"content": answer}}]
        if quote:
            replies.append({"message": {"content": json.dumps({"source": "1", "quote": quote})}})
        with patch.object(app, "ollama", side_effect=replies):
            return app.generate(question, hits)

    def test_one_date_is_not_a_schedule(self):
        focus = evidence_span(self.question, self.schedule)
        self.assertIsNotNone(focus)
        hits = [{"page": 6, "text": self.schedule, "focus": focus}]
        result = self.run_reply(self.question, hits, "January 5, 2027 [1]", "January 5, 2027")
        self.assertEqual(result["mode"], "source_only")

    def test_all_scheduled_dates_without_past_date(self):
        focus = evidence_span(self.question, self.schedule)
        answer = "January 5, 2027, January 19, 2027 and February 2, 2027 [1]"
        self.assertTrue(app.matches_focus(answer, focus))
        self.assertFalse(app.matches_focus(answer.replace("2027", "2028"), focus))

    def test_unrelated_verbatim_quote(self):
        result = self.run_reply(self.roles, self.hits, "No citation", "The board met.")
        self.assertEqual(result["mode"], "source_only")

    def test_both_stages_need_cited_evidence(self):
        reply = "Lee was interim CEO and Pat was reinstated [1]"
        self.assertEqual(self.run_reply(self.roles, self.hits, reply, "Lee became interim CEO.")["mode"],
                         "source_only")
        self.assertEqual(self.run_reply(self.roles, self.hits, reply + "[2]")["mode"], "generated")

    def test_single_role_question(self):
        result = self.run_reply("Who was interim CEO?", self.hits, "Lee [1]")
        self.assertEqual(result["mode"], "generated")

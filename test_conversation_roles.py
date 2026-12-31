"""Regression cases for resolved conversational searches with fixed PDF evidence."""
import unittest
from unittest.mock import patch

import app
import pdf_evidence
from test_group_reliability import passage, reply


class ConversationRoles(unittest.TestCase):
    def setUp(self):
        self.hits = [
            passage("Alder_Studio", "Leila Ford was the interim manager during launch. "
                    "Arun Shah became permanent manager on May 18."),
            passage("Cedar_Tool_Library", "Management Owen Kim served as interim manager. "
                    "Rosa Diaz became permanent manager on June 1."),
        ]
        self.question = "Who held the position before Arun Shah and Rosa Diaz?"
        self.bad = ("Arun Shah and Rosa Diaz held interim management roles before becoming "
                    "permanent managers. Leila Ford was the interim manager at Alder Studio, "
                    "and Owen Kim was the interim manager at Cedar Tool Library [1] [2].")

    def test_bad_opening_claim_not_hidden_by_correct_final_sentence(self):
        with patch.object(app, "ollama", return_value=reply(self.bad)):
            row = app.generate(self.question, self.hits)
        self.assertEqual(row["reason"], "role_history_conflict")
        self.assertEqual(row["mode"], "abstained")

    def test_retry_accepts_correct_roles(self):
        good = "Leila Ford was interim manager [1]. Owen Kim was interim manager [2]."
        with patch.object(app, "ollama", side_effect=[reply(self.bad), reply(good)]):
            row = app.generate(self.question, self.hits)
        self.assertEqual(row["retry_reason"], "role_history_conflict")
        self.assertEqual(row["answer"], good)

    def test_direct_answer_and_reverse_citations(self):
        with patch.object(app, "ollama", side_effect=AssertionError("unexpected model")):
            row = app.answer_with_model(app.Query(question=self.question), self.hits[::-1])
        self.assertEqual(row["reason"], "role_evidence")
        self.assertNotIn("chat_model", row)
        self.assertRegex(row["answer"], r"Leila Ford .*?\[2\]")
        self.assertRegex(row["answer"], r"Owen Kim .*?\[1\]")
        self.assertNotIn("held interim management roles", row["answer"])

    def test_missing_conflicting_or_uncertain_evidence(self):
        self.assertIsNone(pdf_evidence.predecessor_evidence(self.question, self.hits[:1]))
        extra = passage("Other", "Ana Day was interim manager. Rosa Diaz became permanent manager.")
        self.assertIsNone(pdf_evidence.predecessor_evidence(self.question, self.hits+[extra]))
        self.hits[0]["text"] = "Rumor: " + self.hits[0]["text"]
        self.assertIsNone(pdf_evidence.predecessor_evidence(self.question, self.hits))

    def test_single_selection_and_unrelated_role(self):
        hit = passage("Example", "Mira Nash served as interim director. Jo Bell became permanent director.")
        result = pdf_evidence.predecessor_evidence("Who preceded Jo Bell?", [hit])
        self.assertIn("Mira Nash", result)
        self.assertIsNone(pdf_evidence.predecessor_evidence("Who was manager before Jo Bell?", [hit]))
        self.assertFalse(pdf_evidence.interim_conflict("Mira Nash was interim director [1].", [hit]))

    def test_salary_message_preserves_sources(self):
        group = object.__new__(app.PdfGroup)
        group.missing = ["Alder_Studio.pdf"]
        group.search = lambda q: self.hits[1:]
        q = app.Query(question="What was Owen Kim’s annual salary?", generate=True)
        with patch.object(app, "active_pdf", return_value=group), patch.object(app, "ollama", return_value=reply("UNKNOWN")):
            result = app.ask_pdf(q)
        self.assertEqual(result["mode"], "abstained")
        self.assertIn("Owen Kim’s annual salary", result["answer"])
        self.assertNotIn("Alder", result["answer"])
        self.assertEqual(result["sources"], self.hits[1:])
        self.assertIsNone(app.salary_notice("Who was the interim manager?"))

    def test_role_question_retries_wrong_document(self):
        wrong = "Owen Kim served as interim manager according to Alder_Studio.pdf [1]."
        correct = "Owen Kim served as interim manager. [2]"
        with patch.object(app, "ollama", side_effect=[reply(wrong), reply(correct)]):
            row = app.generate("What was Owen Kim’s role?", self.hits)
        self.assertEqual(row["retry_reason"], "role_history_conflict")
        self.assertEqual(row["answer"], correct)
        self.assertEqual(row["attempts"], 2)

    def test_repeated_wrong_role_source_is_rejected(self):
        wrong = "Owen Kim served as interim manager according to Alder_Studio.pdf [1]."
        with patch.object(app, "ollama", return_value=reply(wrong)):
            row = app.generate("What was Owen Kim’s role?", self.hits)
        self.assertEqual(row["mode"], "abstained")
        self.assertEqual(row["reason"], "role_history_conflict")

    def test_recover_after_rejected_retries_in_ask_and_compare(self):
        q = "What was Owen Kim’s role?"
        wrong = "Owen Kim served as interim manager according to Alder_Studio.pdf [1]."
        with patch.object(app, "ollama", return_value=reply(wrong)):
            ask = app.answer_with_model(app.Query(question=q), self.hits)
            compare = app.run_model(q, self.hits, "test")
        for row in (ask, compare):
            self.assertEqual(row["answer"], "“Owen Kim served as interim manager.” [2]")
            self.assertEqual(row["mode"], "extractive")
            self.assertEqual(row["recovery_reason"], "role_history_conflict")
            self.assertEqual(row["attempts"], 2)
        self.assertEqual(compare["citation"], "Recovered excerpt · Auto-cited")

    def test_incomplete_pair_and_predecessor_recovery(self):
        with patch.object(app, "ollama", side_effect=[reply("Arun Shah became permanent manager [1]."),
                                                      reply("UNKNOWN")]):
            first = app.run_model("Who became the permanent manager?", self.hits, "test")
            second = app.run_model(self.question, self.hits, "test")
        self.assertEqual(first["recovery_reason"], "incomplete_role_coverage")
        self.assertIn("Arun Shah became permanent manager on May 18.” [1]", first["answer"])
        self.assertIn("Rosa Diaz became permanent manager on June 1.” [2]", first["answer"])
        self.assertEqual(second["mode"], "extractive")
        self.assertIn("Leila Ford", second["answer"])
        self.assertIn("Owen Kim", second["answer"])

    def test_recovery_preserves_valid_and_unavailable_results(self):
        row = dict(mode="generated", answer="Owen Kim served as interim manager [2].")
        q = "What was Owen Kim’s role?"
        for mode in ("offline", "unavailable", "generated", "extractive"):
            result = dict(row, mode=mode)
            self.assertIs(pdf_evidence.recover_roles(q, self.hits, result), result)

    def test_recovery_rejects_ambiguous_and_unsupported(self):
        row = dict(mode="abstained", reason="model_abstained")
        q = "What was Owen Kim's role?"
        for extra in ("Owen Kim was permanent director.", "Owen Kim was not interim manager.",
                      "Owen Kim was interim manager.", "Rumor: Owen Kim became permanent manager."):
            hits = self.hits + [passage("Other", extra)]
            self.assertIs(pdf_evidence.recover_roles(q, hits, row), row)
        for unsupported in ("What was Owen Kim’s annual salary?", "What was Ben Hill's role?",
                            "Who was the manager before Rosa Diaz and Ben Hill?"):
            self.assertIs(pdf_evidence.recover_roles(unsupported, self.hits, row), row)
        self.assertIs(pdf_evidence.recover_roles("Who became permanent manager?",
                      self.hits + [passage("Other", "No manager recorded.")], row), row)

    def test_reverse_order_and_pdf_line_breaks(self):
        hits = [passage("News", "Mira\nNash served as acting director."), *self.hits]
        row = pdf_evidence.recover_roles("What was Mira Nash's role?", hits, dict(mode="abstained"))
        self.assertEqual(row["answer"], "“Mira Nash served as acting director.” [1]")

    def test_swapped_citations_use_separate_evidence(self):
        q = "Who became the permanent manager?"
        row = dict(mode="generated", answer="Arun Shah [2]. Rosa Diaz [1].")
        recovered = pdf_evidence.recover_roles(q, self.hits, row)
        self.assertEqual(recovered["mode"], "extractive")
        self.assertIn("Arun Shah became permanent manager on May 18.” [1]", recovered["answer"])
        self.assertIn("Rosa Diaz became permanent manager on June 1.” [2]", recovered["answer"])

    def test_replay_preserves_input_and_separates_recovery(self):
        import benchmark_roles
        report = dict(evidence=benchmark_roles.evidence(), rows=[
            dict(model="one", mode="abstained", reason="role_history_conflict",
                 question="What was Owen Kim’s role?"),
            dict(model="one", mode="abstained", reason="model_abstained",
                 question="What was Owen Kim’s annual salary?")])
        with patch.object(app, "ollama", side_effect=AssertionError("unexpected generation")):
            replay = benchmark_roles.replay(report)
        self.assertEqual(report["rows"][0]["mode"], "abstained")
        self.assertEqual(benchmark_roles.counts(replay["rows"])["one"],
                         {"recovered_excerpt": 1, "abstained": 1})
        report["evidence"].reverse()
        with self.assertRaises(ValueError):
            benchmark_roles.replay(report)

"""The Questions pages count like Home and claim only what the stored answers show."""
import unittest

from agents.plan import questions_view as view

TRACKED = [{"id": 1, "type": "branded"}, {"id": 2, "type": "local-seo"}]
CHECK = {
    "questions": [{"id": "q1", "text": "Is Ember good?"}, {"id": "q2", "text": "Best steak in Soho?"}],
    "results": {
        "q1": {"providers": {"chatgpt": {"fetch_status": "ok", "mentioned": True, "llm_response": "**Ember** is liked [1]."}}},
        "q2": {"providers": {
            "gemini": {"fetch_status": "failed"},
            "chatgpt": {"fetch_status": "ok", "mentioned": False, "llm_response": "## Picks\nTry [Flat Iron](https://x.com) first.",
                        "references": ["timeout.com", "https://www.ember.example/menu", "timeout.com"]},
        }},
    },
}


class Pages(unittest.TestCase):
    def test_list_counts_questions_named_by_at_least_one_ai(self):
        out = view.question_list(CHECK, TRACKED)
        self.assertEqual((out["named"], out["total"]), (1, 2))
        self.assertEqual([(q["type"], q["named_by"], q["answered"]) for q in out["questions"]], [("branded", 1, 1), ("local-seo", 0, 1)])

    def test_detail_shows_the_answer_who_was_named_and_where_it_came_from(self):
        jobs = [{"instruction": "A", "targets": []}, {"instruction": "B", "targets": [{"id": "q2"}]}]
        out = view.question_detail(CHECK, TRACKED, "q2", "ember.example", ["Flat Iron", "Goodman"], jobs)
        chatgpt, gemini = out["answers"]
        self.assertEqual(chatgpt["text"], "Picks\nTry Flat Iron first.")
        self.assertEqual(chatgpt["named_instead"], ["Flat Iron"])
        self.assertEqual([s["label"] for s in chatgpt["sources"]], ["Time Out", "Your website"])
        self.assertEqual((gemini["answered"], gemini["text"]), (False, ""))
        self.assertEqual(out["plan_jobs"], [{"number": 2, "instruction": "B", "done": False}])
        self.assertIsNone(view.question_detail(CHECK, TRACKED, "q9", "", [], []))

    def test_a_call_that_got_no_reply_is_not_an_answer(self):
        filler = 'For "Q?", your brand (a.com) was not clearly verified in the top returned results. No strong third-party domain evidence was captured for this query.'
        check = {"questions": [{"id": "q1", "text": "Q?"}], "results": {"q1": {"providers": {
            "claude": {"fetch_status": "ok", "mentioned": False, "llm_response": filler},
            "chatgpt": {"fetch_status": "ok", "mentioned": True, "llm_response": "Yes."}}}}}
        self.assertEqual(view.question_list(check, [])["questions"][0]["answered"], 1)
        claude = view.question_detail(check, [], "q1", "a.com", [], [])["answers"][1]
        self.assertEqual((claude["ai"], claude["answered"], claude["text"]), ("claude", False, ""))
        self.assertEqual(view.plain_answer("Target a.com was not verified in top returned results."), "")

    def test_changing_one_question_keeps_the_rest_and_its_group(self):
        tracked = [{"id": 1, "type": "branded", "query": "Is Ember good?"}, {"id": 2, "type": "local-seo", "query": "Best steak in Soho?"}]
        out, problem = view.change_question(tracked, "q2", "  where to eat   steak in soho ")
        self.assertEqual((problem, out[0], out[1]), ("", tracked[0], {"id": 2, "type": "local-seo", "query": "where to eat steak in soho"}))
        self.assertEqual(view.saved_text(out, "q2"), "where to eat steak in soho")
        for qid, text in (("q2", "short"), ("q9", "a long enough question"), ("q2", "is ember GOOD?")):
            self.assertEqual(view.change_question(tracked, qid, text)[0], [])


if __name__ == "__main__":
    unittest.main()

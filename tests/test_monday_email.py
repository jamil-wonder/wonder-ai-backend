"""The Monday email says only what two real checks and the plan show."""
import unittest
from unittest import mock

import main
from agents.plan import monday

AIS = ["perplexity", "chatgpt", "claude", "gemini"]


def check(rows, ladder=None, rivals=()):
    """rows: {id: (question, set of AIs that named the business)}; rivals: ids whose answers name rival.com"""
    return {
        "questions": [{"id": k, "text": v[0]} for k, v in rows.items()],
        "results": {k: {"providers": {a: {"fetch_status": "ok", "mentioned": a in v[1], "llm_response": "Try rival.com." if k in rivals else ""} for a in AIS}} for k, v in rows.items()},
        "market_ladder": ladder or {},
    }


def ladder(*order):
    return {"measured": True, "rows": [{"domain": d, "is_user": d == "me.com"} for d in order]}


BEFORE = check({
    "q1": ("stay in rye", set()),
    "q2": ("sunday lunch", {"gemini", "claude"}),
    "q3": ("group dinner", {"chatgpt"}),
}, ladder("rival.com", "me.com", "other.com"), rivals=("q1", "q2", "q3"))
AFTER = check({
    "q1": ("stay in rye", {"chatgpt", "claude"}),
    "q2": ("sunday lunch", {"claude"}),
    "q3": ("group dinner", set()),
}, ladder("me.com", "rival.com", "other.com"), rivals=("q1",))


def job(title, targets=(), done="2026-12-01T10:00:00Z", kind="content", draft=None):
    return {"id": title, "type": kind, "instruction": title, "minutes": 25, "why": "No AI named you.",
            "targets": [{"id": t, "text": BEFORE["questions"][int(t[1]) - 1]["text"]} for t in targets],
            "draft": draft, "done_at": done}


class Movement(unittest.TestCase):
    def test_losses_first_then_the_competitor_change_three_lines_at_most(self):
        lines = monday.what_moved(AFTER, BEFORE)
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], "Lost: “group dinner”. No AI names you now.")
        self.assertEqual(lines[1], "“sunday lunch”: Gemini stopped naming you.")
        self.assertIn("1st of 3, up from 2nd", lines[2])

    def test_a_different_competitor_set_is_not_a_movement(self):
        other = {**AFTER, "market_ladder": ladder("me.com", "new.com", "other.com")}
        self.assertFalse(any("competitors" in l for l in monday.what_moved(other, BEFORE)))

    def test_a_reworded_question_is_not_compared(self):
        edited = check({"q1": ("somewhere to stay in rye", {"chatgpt"})})
        self.assertEqual(monday.what_moved(edited, BEFORE), [])

    def test_subjects_for_up_same_and_first_week(self):
        self.assertEqual(monday.subject(66, 62, 3), "66 this week, up 4. Your 3 jobs for this week")
        self.assertEqual(monday.subject(66, 66.3, 1), "66, same as last week. Your 1 job for this week")
        self.assertEqual(monday.subject(66, None, 0), "Your Wonderscore is 66")

    def test_score_line_counts_named_questions(self):
        self.assertEqual(monday.score_line(66, 62, AFTER, BEFORE),
                         "Your Wonderscore is 66, up 4 from last week. AI now names you in 2 of your 3 questions.".replace(" now names", " names"))


class Look(unittest.TestCase):
    def test_headline_and_the_lines_beside_the_score(self):
        self.assertEqual(monday.headline(66, 62, True), "Up 4 this week. Here's your new plan")
        self.assertEqual(monday.headline(66, 66, False), "Same score as last week")
        self.assertEqual(monday.headline(66, None, True), "Your Wonderscore is 66. Here's your new plan")
        self.assertEqual(monday.card_lines(66, 62, AFTER, BEFORE),
                         ("AI names you in 2 of your 3 questions", "Your score went from 62 to 66."))
        self.assertEqual(monday.card_lines(66, None, AFTER, None)[1], "Your Wonderscore, out of 100.")


class Work(unittest.TestCase):
    def test_a_change_is_reported_as_since_not_because(self):
        lines = monday.work_done([job("Add a stay page", ["q1"]), job("Add a dinner page", ["q3"]), job("Add code")], AFTER, BEFORE)
        self.assertEqual(lines[0], "Since you did “Add a stay page”, ChatGPT and Claude now name you for “stay in rye”.")
        self.assertIn("hasn't shown a change yet", lines[1])
        self.assertIn("isn't tied to one question", lines[2])

    def test_first_week_has_no_movement_or_work(self):
        _, html, text = monday.build_email(
            name="Sam", business_name="Ember", score=66, previous_score=None, current=AFTER, previous=None,
            jobs=[job("Add <b>x</b>", done=None, draft={"kind": "page", "fill_in": ["PRICE"]})], finished=[],
            plan_url="https://app/plan", settings_url="https://app/settings")
        self.assertNotIn("What moved", text)
        self.assertNotIn("What your work did", text)
        self.assertIn("The page is written for you. Fill in the parts in [square brackets].", text)
        self.assertIn("Add &lt;b&gt;x&lt;/b&gt;", html)
        self.assertEqual(html.count("Open my plan"), 1)
        self.assertIn("Change or stop these emails: https://app/settings", text)


class Sending(unittest.IsolatedAsyncioTestCase):
    async def test_no_finished_score_means_no_email(self):
        runs = mock.Mock(find_one=mock.AsyncMock(return_value={"wonder_score": None}))
        send = mock.AsyncMock(return_value=True)
        with mock.patch.object(main, "scan_runs_col", runs), mock.patch.object(main, "send_email", send):
            out = await main.send_monday_email(business={"_id": "b"}, user_doc={"email": "a@b.co"}, scan_run_id="r",
                                               check=AFTER, previous_check=BEFORE)
        self.assertIsNone(out)
        send.assert_not_awaited()

    async def test_the_email_reports_the_apps_score_and_this_checks_plan(self):
        runs = mock.Mock(find_one=mock.AsyncMock(return_value={"wonder_score": 66.4}))
        biz = {"_id": "b", "user_id": "u", "businessName": "Ember",
               "wonder_scores": [{"run_id": "old", "score": 62}, {"run_id": "r", "score": 66.4}]}
        send = mock.AsyncMock(return_value=True)
        plan = {"check_job_id": "now", "jobs": [job("Add a stay page", done=None)]}
        with mock.patch.object(main, "scan_runs_col", runs), mock.patch.object(main, "send_email", send), \
                mock.patch.object(main, "businesses_col", mock.Mock(find_one=mock.AsyncMock(return_value=biz))), \
                mock.patch.object(main, "_ensure_weekly_plan", mock.AsyncMock(return_value=plan)), \
                mock.patch.object(main, "_plan_finished_since", mock.AsyncMock(return_value=[])):
            await main.send_monday_email(business=biz, user_doc={"email": "a@b.co"}, scan_run_id="r",
                                         check={**AFTER, "job_id": "now"}, previous_check={**BEFORE, "created_at": "x"})
        to, subject, _, text = send.await_args.args
        self.assertEqual(subject, "66 this week, up 4. Your 1 job for this week")
        self.assertIn("Add a stay page", text)
        self.assertIn("/plan?business=b", text)


if __name__ == "__main__":
    unittest.main()

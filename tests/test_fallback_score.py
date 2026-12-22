import unittest

from agents.phase5.scoring import compute_run_health


def results(gemini_ok: bool, claude_ok: bool = True):
    def cell(ok):
        return {"status": "ok", "mentioned": True} if ok else {"status": "failed", "error": "402"}
    row = {"providers": {"perplexity": cell(True), "chatgpt": cell(True), "claude": cell(claude_ok), "gemini": cell(gemini_ok)}}
    return {f"q{i}": row for i in range(20)}


class FallbackScoreTests(unittest.TestCase):
    def test_waits_for_all_four_before_the_wait_is_over(self):
        h = compute_run_health(results(False), fallback=False)
        self.assertTrue(h["incomplete"])
        self.assertEqual(h["fallback_missing"], [])

    def test_one_missing_ai_is_left_out_after_the_wait(self):
        h = compute_run_health(results(False), fallback=True)
        self.assertFalse(h["incomplete"])
        self.assertEqual(h["fallback_missing"], ["gemini"])

    def test_two_missing_ais_never_score(self):
        h = compute_run_health(results(False, claude_ok=False), fallback=True)
        self.assertTrue(h["incomplete"])
        self.assertTrue(h["two_or_more_failed"])

    def test_all_four_answering_is_unchanged(self):
        h = compute_run_health(results(True), fallback=True)
        self.assertFalse(h["incomplete"])
        self.assertEqual(h["fallback_missing"], [])


if __name__ == "__main__":
    unittest.main()


class LeftOutNote(unittest.TestCase):
    def test_note_names_the_ai(self):
        from agents.phase5.held import left_out
        self.assertEqual(left_out({"fallback_missing": ["gemini"]})["message"],
                         "Gemini didn't answer this time, so this score is from three AIs. We'll add it when it does.")
        self.assertIsNone(left_out({"fallback_missing": []}))


class Unnameable(unittest.TestCase):
    def test_boss_examples_are_rejected(self):
        from agents.phase5.questions import unnameable_question
        for q in ("How much do London agencies charge to manage marketing for restaurants and hotels?",
                  "What do restaurant marketing agencies in South East England charge for social media and content?",
                  "How do marketing agencies in South East England run campaigns for hospitality brands?"):
            self.assertTrue(unnameable_question(q), q)
        for q in ("who's good at marketing for restaurants in london?", "best marketing agency for hotels in kent?"):
            self.assertFalse(unnameable_question(q), q)


class NamedByMost(unittest.TestCase):
    def test_counts_only_questions_most_ais_named(self):
        from agents.plan.monday import named_by_most_count
        def q(*named):
            return {"providers": {ai: {"fetch_status": "ok", "status": "Mentioned" if ai in named else "Not Mentioned", "mentioned": ai in named}
                                  for ai in ("chatgpt", "claude", "gemini")}}
        job = {"results": {"q1": q("chatgpt", "claude", "gemini"), "q2": q("chatgpt"), "q3": q("chatgpt", "claude"), "q4": q()}}
        self.assertEqual(named_by_most_count(job), 2)


class BrandedByDescription(unittest.TestCase):
    PROFILE = {"category": "Professional Services", "sub_type": "Marketing agency for restaurants", "location": "London, UK"}

    def test_naming_alone_does_not_count(self):
        from agents.phase5.scoring import described_correctly, compute_mention_rate
        good = "The Wonder Agency is a marketing agency in London that works with restaurants."
        wrong = "The Wonder Agency is a software company based in Leeds."
        self.assertTrue(described_correctly(good, self.PROFILE))
        self.assertFalse(described_correctly(wrong, self.PROFILE))
        def cell(text):
            return {"fetch_status": "ok", "status": "Mentioned", "mentioned": True, "llm_response": text}
        rows = {"1": {"providers": {p: cell(wrong) for p in ("perplexity", "chatgpt", "claude", "gemini")}}}
        qs = [{"id": 1, "category": "branded"}]
        self.assertEqual(compute_mention_rate(rows, qs), 100.0)            # old behaviour without a profile
        self.assertEqual(compute_mention_rate(rows, qs, self.PROFILE), 0.0)  # now judged on the description


class ForcedFailure(unittest.TestCase):
    def test_only_the_named_ai_on_the_named_site(self):
        import os
        from unittest import mock
        from agents.phase5.analysis import _forced_failure
        with mock.patch.dict(os.environ, {"PHASE5_FORCE_FAIL": "gemini@thewonderagency.co"}):
            self.assertTrue(_forced_failure("gemini", "https://www.thewonderagency.co/"))
            self.assertFalse(_forced_failure("claude", "https://thewonderagency.co"))
            self.assertFalse(_forced_failure("gemini", "https://other.com"))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PHASE5_FORCE_FAIL", None)
            self.assertFalse(_forced_failure("gemini", "https://thewonderagency.co"))


class WebsiteHealthByType(unittest.TestCase):
    SCRAPE = {"fetch": {"ok": True}, "scores": {"total": 68,
              "coreIdentity": {"businessName": 8, "description": 9, "logo": 4, "language": 4},
              "contact": {"phone": 10, "address": 0, "email": 7},
              "operating": {"hoursVisible": 0, "hoursStructured": 0},
              "trust": {"booking": 0, "socialLinks": 8},
              "schema": {"total": 10}, "technical": {"ssl": 3, "mobile": 2, "sitemap": 2, "canonical": 2, "robots": 1}}}

    def test_an_agency_is_not_marked_down_for_hours_or_booking(self):
        from agents.plan.website_view import view
        out = view(self.SCRAPE, [], [], "Professional Services", "Marketing agency")
        keys = [l["key"] for l in out["lines"]]
        self.assertNotIn("hours", keys); self.assertNotIn("booking", keys)
        self.assertEqual(out["health"], 68 + 15 + 7)
        contact = next(l for l in out["lines"] if l["key"] == "contact")
        self.assertEqual(contact["title"], "Your address")

    def test_a_restaurant_keeps_both(self):
        from agents.plan.website_view import view
        out = view(self.SCRAPE, [], [], "Restaurant & Food", "")
        keys = [l["key"] for l in out["lines"]]
        self.assertIn("hours", keys); self.assertIn("booking", keys)
        self.assertEqual(out["health"], 68)


class FallbackRetry(unittest.TestCase):
    def test_a_three_ai_score_keeps_asking_the_missing_one(self):
        from datetime import datetime
        from agents.phase5 import held
        now = datetime(2026, 12, 20, 12, 0)
        job = {"status": "completed", "created_at": "2026-12-20T10:00:00Z", "updated_at": "2026-12-20T11:40:00Z",
               "auto_retries": 3, "run_health": {"fallback_missing": ["gemini"]}}
        self.assertTrue(held.fallback_retry_due(job, now))                                   # 15 min since last try
        self.assertFalse(held.fallback_retry_due({**job, "updated_at": "2026-12-20T11:55:00Z"}, now))
        self.assertFalse(held.fallback_retry_due({**job, "run_health": {"fallback_missing": []}}, now))
        self.assertFalse(held.fallback_retry_due({**job, "created_at": "2026-12-10T10:00:00Z"}, now))  # past 48 hours


class RetryAppliesTheFallback(unittest.TestCase):
    def test_the_retry_path_uses_the_same_wait_rule_as_the_first_pass(self):
        # found live 22 Dec: retries kept saying "incomplete" because only the first pass passed fallback=
        import pathlib, re
        src = pathlib.Path(__file__).resolve().parents[1].joinpath("main_parts", "part_09.py").read_text(encoding="utf-8")
        retry = src.split("async def _retry_failed_phase5_items", 1)[1].split("async def _process_phase5_job", 1)[0]
        self.assertRegex(retry, r"compute_run_health\(results, fallback=_waited\)")
        self.assertNotRegex(retry, r"compute_run_health\(results\)")


class TeamAlert(unittest.IsolatedAsyncioTestCase):
    async def test_one_email_per_ai_per_window(self):
        from unittest import mock
        import main
        main._AI_ALERT_AT.clear()
        sent = []
        async def fake_send(to, subject, html, text, reply_to=None): sent.append(subject); return True
        health = {"models_unusable": ["gemini"]}
        results = {"q1": {"providers": {"gemini": {"error_detail": "402 credits depleted"}}}}
        with mock.patch.object(main, "send_email", fake_send), mock.patch.object(main, "CONTACT_NOTIFY_EMAIL", "ops@example.com"):
            await main._alert_team_ai_down(health, results, {"url": "x.com", "job_id": "j"})
            await main._alert_team_ai_down(health, results, {"url": "x.com", "job_id": "j"})
            await main._alert_team_ai_down({"models_unusable": ["gemini", "claude"]}, results, {"url": "x.com", "job_id": "j"})
        self.assertEqual(len(sent), 2)
        self.assertIn("NO SCORE", sent[1])


class HealthInput(unittest.IsolatedAsyncioTestCase):
    async def test_agency_score_input_matches_the_website_page(self):
        from unittest import mock
        from bson import ObjectId
        import main
        oid = ObjectId()
        biz = {"_id": oid, "category": "Professional Services", "sub_type": "Marketing agency",
               "latest_scrape_result": WebsiteHealthByType.SCRAPE}
        class Col:
            async def find_one(self, q, p=None): return biz
        with mock.patch.object(main, "businesses_col", Col()):
            self.assertEqual(await main._health_for_business(str(oid), 68), 90)       # hours + booking not marked down
            self.assertEqual(await main._health_for_business(str(oid), 50), 50)       # a different scan: left alone
            biz["category"] = "Restaurant & Food"; biz["sub_type"] = ""
            self.assertEqual(await main._health_for_business(str(oid), 68), 68)       # restaurants keep both

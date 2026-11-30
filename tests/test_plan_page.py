"""The Plan page's extras: social posts, "coming up", and quote enquiries."""
import unittest
from unittest import mock

from bson import ObjectId
from fastapi import HTTPException

import main
from agents.plan import engine
from agents.plan.quote import quote_email
from tests.test_weekly_plan import job

GAP = {"id": "q6", "text": "Where can groups eat?", "lost": True, "missed": ["claude"], "rivals": []}
SOURCE = {"domain": "timeout.com", "kind": "publication", "name": "Time Out", "answers": 3, "gaps": [GAP], "ais": ["Claude"]}


class Extras(unittest.TestCase):
    def test_a_social_post_comes_with_the_page_when_one_was_written(self):
        draft = {"title": "Groups", "body": "We host groups. " * 20}
        with_post = engine.content_job([GAP], "group dining", draft, 1, "Planning a get-together? Come and eat with us in Soho. [BOOKING LINK]")
        self.assertEqual(with_post["social"]["title"], "Group dining post")
        self.assertEqual(with_post["social"]["fill_in"], ["BOOKING LINK"])
        self.assertNotIn("social", engine.content_job([GAP], "group dining", draft, 1, ""))

    def test_coming_up_is_two_real_candidates_not_already_picked(self):
        items = engine.coming_up([job("website", "a")], [job("website", "a"), job("website", "b")], [GAP], [SOURCE], set(), "Ember")
        self.assertEqual([i["type"] for i in items], ["website", "content"])
        self.assertEqual(items[0]["key"], "website:b")
        self.assertIn("Where can groups eat?", items[1]["title"])
        only_bonus = engine.coming_up([], [], [], [SOURCE], set(), "Ember")
        self.assertEqual(only_bonus[0]["title"], "Ask Time Out to include Ember")

    def test_quote_email_escapes_what_was_typed_and_keeps_a_one_line_subject(self):
        subject, html, text = quote_email({"business_name": "Ember\nBcc: x@y.z", "name": "<b>Sam</b>", "email": "s@e.co",
                                           "jobs": [{"instruction": "Add a page"}]})
        self.assertNotIn("\n", subject)
        self.assertIn("&lt;b&gt;Sam&lt;/b&gt;", html)
        self.assertIn("- Add a page", text)


class Quote(unittest.IsolatedAsyncioTestCase):
    async def _ask(self, send_result, **change):
        enquiries = mock.Mock(count_documents=mock.AsyncMock(return_value=0), update_one=mock.AsyncMock(),
                              insert_one=mock.AsyncMock(return_value=mock.Mock(inserted_id="e1")))
        send = mock.AsyncMock(return_value=send_result)
        bid = str(ObjectId())
        plan = {"jobs": [job("content", "c"), job("bonus", "d"), job("website", "w", done="2026-12-01")]}
        request = main.PlanQuoteRequest(**{"job_id": "content:c", "name": "Sam", "email": "sam@ember.co", "all_jobs": True, **change})
        with mock.patch.object(main, "_plan_business", mock.AsyncMock(return_value={"businessName": "Ember", "url": "https://e.co"})), \
                mock.patch.object(main, "_plan_latest", mock.AsyncMock(return_value=plan)), \
                mock.patch.object(main, "quote_enquiries_col", enquiries), mock.patch.object(main, "send_email", send), \
                mock.patch.object(main, "CONTACT_NOTIFY_EMAIL", "team@agency.co"):
            return await main.api_plan_quote(bid, request, {"id": "u1"}), enquiries, send

    async def test_saved_and_sent_to_the_team_with_unfinished_jobs_only(self):
        out, enquiries, send = await self._ask(True)
        self.assertTrue(out["success"])
        saved = enquiries.insert_one.await_args.args[0]
        self.assertEqual([j["id"] for j in saved["jobs"]], ["content:c", "bonus:d"])
        self.assertEqual(send.await_args.args[0], "team@agency.co")
        self.assertEqual(send.await_args.kwargs["reply_to"], "sam@ember.co")

    async def test_not_received_unless_the_email_went(self):
        with self.assertRaises(HTTPException) as caught:
            await self._ask(False)
        self.assertEqual(caught.exception.status_code, 502)

    async def test_a_bad_email_is_refused(self):
        with self.assertRaises(HTTPException) as caught:
            await self._ask(True, email="sam@ember")
        self.assertEqual(caught.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()

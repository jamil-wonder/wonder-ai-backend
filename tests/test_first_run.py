"""J5: the first run is ONE scan run - website scan then the Search Tracker - with a status the progress screen reads."""
import asyncio
import unittest
from unittest import mock

from fastapi import HTTPException

from tests.test_scan_run import FakeCol, ObjectId, main

GOOD = {"scores": {"total": 70}, "businessName": "Cornus", "fetch": {"ok": True, "http_status": 200, "reason": None}}
BAD = {"scores": {"total": 21}, "fetch": {"ok": False, "http_status": 404, "reason": "The website answered with an error (HTTP 404)."}}
QUESTIONS = [{"id": "q1", "text": "Best French restaurant in Belgravia?", "category": "local-seo"}]


class IdCol(FakeCol):
    async def insert_one(self, doc):
        doc.setdefault("_id", ObjectId())
        self.docs.append(doc)


class FirstRun(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bid = ObjectId()
        self.biz = FakeCol([{"_id": self.bid, "user_id": "u1", "url": "cornus.co.uk", "businessName": "Cornus", "category": "Restaurant & Food", "location": "Belgravia"}])
        self.runs, self.jobs, self.notes = FakeCol(), IdCol(), IdCol()
        self.users = FakeCol([{"_id": "u1", "email_verified": True}])
        patchers = [
            mock.patch.object(main, "businesses_col", self.biz),
            mock.patch.object(main, "scan_runs_col", self.runs),
            mock.patch.object(main, "phase5_jobs_col", self.jobs),
            mock.patch.object(main, "notifications_col", self.notes),
            mock.patch.object(main, "users_col", self.users),
            mock.patch.object(main, "_upsert_user_business", mock.AsyncMock(return_value={})),
            mock.patch.object(main, "_scan_run_active_for", mock.AsyncMock(return_value={})),
        ]
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)
        self.user = {"id": "u1", "email": "a@b.com"}

    async def _start(self, scrape_result):
        run_id = await main._scan_run_create(business_id=str(self.bid), user_id="u1", url="cornus.co.uk", trigger="first_run", legs=["crawl", "tracker"])
        with mock.patch.object(main, "_run_scrape_worker", return_value=scrape_result):
            await main._first_run_background(run_id, self.biz.docs[0], self.user, QUESTIONS)
        return run_id

    async def test_unverified_email_cannot_start_the_first_scan(self):
        from fastapi import HTTPException

        self.users.docs[0]["email_verified"] = False
        req = main.FirstRunRequest(questions=[main.FirstRunQuestion(id=1, type="branded", label="Branded", query="Is Cornus good?")]) if hasattr(main, "FirstRunQuestion") else None
        if req is None:
            self.skipTest("request model not exported")
        with self.assertRaises(HTTPException) as ctx:
            await main.api_user_business_first_run(str(self.bid), req, self.user)
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertEqual(len(self.jobs.docs), 0)

    async def test_good_site_queues_the_tracker_on_the_same_run(self):
        run_id = await self._start(GOOD)
        run = await self.runs.find_one({"run_id": run_id})
        self.assertEqual(run["legs"]["crawl"]["status"], "ok")
        self.assertEqual(run["legs"]["tracker"]["status"], "running")
        self.assertEqual(len(self.jobs.docs), 1)
        job = self.jobs.docs[0]
        self.assertEqual((job["scan_run_id"], job["scan_run_finalize"], job["status"]), (run_id, True, "queued"))
        self.assertEqual(run["status"], "running")               # not finished: the AI questions are still to run
        self.assertEqual(self.biz.docs[0]["last_crawl"]["ok"], True)

    async def test_failed_site_stops_before_spending_on_the_ai_models(self):
        run_id = await self._start(BAD)
        run = await self.runs.find_one({"run_id": run_id})
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["legs"]["crawl"]["http_status"], 404)
        self.assertEqual(run["legs"]["tracker"]["status"], "skipped")
        self.assertEqual(self.jobs.docs, [])
        self.assertFalse(self.biz.docs[0]["last_crawl"]["ok"])

    async def test_scrape_exception_is_a_failed_scan_not_a_crash(self):
        run_id = await main._scan_run_create(business_id=str(self.bid), user_id="u1", url="x", trigger="first_run", legs=["crawl", "tracker"])
        with mock.patch.object(main, "_run_scrape_worker", side_effect=RuntimeError("boom")):
            await main._first_run_background(run_id, self.biz.docs[0], self.user, QUESTIONS)
        run = await self.runs.find_one({"run_id": run_id})
        self.assertEqual(run["status"], "failed")
        self.assertEqual(self.jobs.docs, [])

    async def test_endpoint_saves_and_locks_the_questions_and_starts_one_run(self):
        started = []

        def fake_future(coro):
            started.append(coro)
            coro.close()

        req = main.FirstRunRequest(questions=[main.FirstRunQuestion(id=1, type="branded", label="Branded", query="What is Cornus like?")])
        with mock.patch.object(main.asyncio, "ensure_future", fake_future):
            out = await main.api_user_business_first_run(str(self.bid), req, self.user)
        self.assertFalse(out["already_running"])
        self.assertEqual(len(started), 1)
        biz = self.biz.docs[0]
        self.assertTrue(biz["questionsLocked"])
        self.assertEqual(biz["trackedQuestions"][0]["query"], "What is Cornus like?")
        run = await self.runs.find_one({"run_id": out["run_id"]})
        self.assertEqual((run["trigger"], sorted(run["legs"])), ("first_run", ["crawl", "tracker"]))

    async def test_endpoint_needs_questions_and_own_business(self):
        with self.assertRaises(HTTPException) as cm:
            await main.api_user_business_first_run(str(self.bid), main.FirstRunRequest(questions=[]), self.user)
        self.assertEqual(cm.exception.status_code, 422)
        with self.assertRaises(HTTPException) as cm:
            await main.api_user_business_first_run(str(self.bid), main.FirstRunRequest(questions=[main.FirstRunQuestion(id=1, query="q?")]), {"id": "someone-else"})
        self.assertEqual(cm.exception.status_code, 404)

    async def test_status_endpoint_shows_progress_and_is_private(self):
        run_id = await self._start(GOOD)
        self.jobs.docs[0].update({"processed": 7, "total": 20})
        out = await main.api_scan_run_status(run_id, self.user)
        self.assertEqual(out["legs"]["crawl"]["status"], "ok")
        self.assertEqual(out["tracker_progress"]["processed"], 7)
        self.assertIsNone(out["wonder_score"])
        with self.assertRaises(HTTPException) as cm:
            await main.api_scan_run_status(run_id, {"id": "someone-else"})
        self.assertEqual(cm.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()


class RunModelsProgressTests(unittest.TestCase):
    def test_counts_answered_mentioned_and_failed_per_model(self):
        import main

        results = {
            "q1": {"providers": {
                "chatgpt": {"fetch_status": "ok", "mentioned": True},
                "claude": {"fetch_status": "ok", "mentioned": False},
                "perplexity": {"fetch_status": "failed"},
            }},
            "q2": {"providers": {
                "chatgpt": {"fetch_status": "ok", "status": "Mentioned"},
                "claude": {"fetch_status": "ok", "mentioned": False},
            }},
        }
        out = main._run_models_progress(results)
        self.assertEqual(out["chatgpt"], {"answered": 2, "mentioned": 2, "failed": 0})
        self.assertEqual(out["claude"], {"answered": 2, "mentioned": 0, "failed": 0})
        self.assertEqual(out["perplexity"], {"answered": 0, "mentioned": 0, "failed": 1})
        self.assertEqual(out["gemini"], {"answered": 0, "mentioned": 0, "failed": 0})

    def test_no_results_is_all_zero(self):
        import main

        self.assertEqual(main._run_models_progress(None)["chatgpt"]["answered"], 0)


class LastProblemTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_latest_run_is_reported_and_a_newer_complete_run_clears_it(self):
        import main
        from unittest import mock

        class Cursor:
            def __init__(self, docs):
                self.docs = docs

            def sort(self, key, direction):
                self.docs = sorted(self.docs, key=lambda d: d.get(key) or "", reverse=direction < 0)
                return self

            def __aiter__(self):
                async def gen():
                    for d in self.docs:
                        yield d
                return gen()

        class Runs:
            def __init__(self, docs):
                self.docs = docs

            def find(self, q, projection=None):
                ids, statuses = q["business_id"]["$in"], q["status"]["$in"]
                return Cursor([d for d in self.docs if d["business_id"] in ids and d["status"] in statuses])

        runs = Runs([
            {"run_id": "r1", "business_id": "b1", "status": "failed", "legs": {"crawl": {"status": "failed", "error": "We couldn't read the website."}}, "created_at": "2026-10-18T10:00:00Z"},
            {"run_id": "r2", "business_id": "b2", "status": "failed", "legs": {"crawl": {"status": "failed", "error": "x"}}, "created_at": "2026-10-18T09:00:00Z"},
            {"run_id": "r3", "business_id": "b2", "status": "complete", "legs": {}, "created_at": "2026-10-18T11:00:00Z"},
        ])
        with mock.patch.object(main, "scan_runs_col", runs):
            out = await main._scan_run_last_problem_for(["b1", "b2", "b3"])
        self.assertEqual(out["b1"]["reason"], "We couldn't read the website.")
        self.assertNotIn("b2", out)
        self.assertNotIn("b3", out)

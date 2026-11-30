"""L1: a website scan that did not really reach the website never becomes a Wonder Score."""
import unittest
from unittest import mock

from scraping.fetch_check import assess_fetch, visible_text_length
from tests.test_scan_run import FakeCol, main, ObjectId

PAGE = "<html><body><h1>Cornus</h1><p>" + "We serve good food in the heart of the city. " * 5 + "</p></body></html>"


class AssessFetch(unittest.TestCase):
    def test_good_page(self):
        self.assertEqual(assess_fetch(200, PAGE), {"ok": True, "http_status": 200, "reason": None})

    def test_http_error_is_a_failure_with_the_status(self):
        for status in (403, 404, 500, 503):
            r = assess_fetch(status, PAGE)
            self.assertFalse(r["ok"])
            self.assertEqual(r["http_status"], status)
            self.assertIn(str(status), r["reason"])

    def test_security_check_page_is_a_failure(self):
        r = assess_fetch(200, PAGE, blocked=True)
        self.assertFalse(r["ok"])
        self.assertIn("blocked", r["reason"])

    def test_empty_or_script_only_page_is_a_failure(self):
        for html in ("", "<html><body></body></html>", "<html><script>" + "x" * 5000 + "</script></html>"):
            self.assertFalse(assess_fetch(200, html)["ok"])

    def test_unknown_status_with_real_content_is_ok(self):
        self.assertTrue(assess_fetch(None, PAGE)["ok"])

    def test_visible_text_ignores_scripts_and_styles(self):
        self.assertEqual(visible_text_length("<style>a{}</style><p>hello  world</p><script>x()</script>"), 11)


class FailedCrawlRun(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bid = ObjectId()
        self.biz = FakeCol([{"_id": self.bid, "url": "x.com", "latest_wonder_score": 40, "latest_phase1_score": 80}])
        self.runs = FakeCol()
        self.jobs = FakeCol()
        for p in (
            mock.patch.object(main, "businesses_col", self.biz),
            mock.patch.object(main, "scan_runs_col", self.runs),
            mock.patch.object(main, "phase5_jobs_col", self.jobs),
        ):
            p.start()
            self.addCleanup(p.stop)

    async def _run(self, result):
        await main._record_manual_crawl_run({"id": "u1"}, self.biz.docs[0], result)
        return self.runs.docs[0]

    async def test_failed_fetch_gives_no_score_and_records_why(self):
        run = await self._run({"scores": {"total": 55}, "fetch": {"ok": False, "http_status": 403, "reason": "The website answered with an error (HTTP 403)."}})
        self.assertEqual(run["status"], "failed")
        self.assertIsNone(run["wonder_score"])
        self.assertEqual(run["legs"]["crawl"]["http_status"], 403)
        biz = self.biz.docs[0]
        self.assertEqual(biz["latest_wonder_score"], 40)  # nothing new was written
        self.assertFalse(biz["last_crawl"]["ok"])
        self.assertEqual(biz["last_crawl"]["http_status"], 403)

    async def test_good_fetch_records_ok(self):
        await self._run({"scores": {"total": 55}, "fetch": {"ok": True, "http_status": 200, "reason": None}})
        self.assertTrue(self.biz.docs[0]["last_crawl"]["ok"])
        self.assertEqual(self.runs.docs[0]["legs"]["crawl"]["status"], "ok")

    async def test_phase1_score_helper(self):
        self.assertIsNone(main._phase1_score_of({"scores": {"total": 55}, "fetch": {"ok": False}}))
        self.assertEqual(main._phase1_score_of({"scores": {"total": 55}, "fetch": {"ok": True}}), 55)
        self.assertEqual(main._phase1_score_of({"scores": {"total": 55}}), 55)  # older result without a verdict


if __name__ == "__main__":
    unittest.main()

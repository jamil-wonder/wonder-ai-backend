"""Competitor suggestions are checked against their own homepages and ranked."""
import unittest
from unittest import mock

from agents.phase5 import competitor_check as cc

CANDIDATES = [{"domain": d, "url": f"https://{d}/", "name": d} for d in ("pos-suite.com", "store-b.com", "store-a.com", "unread.com")]


class ApplyVerdicts(unittest.TestCase):
    def test_wrong_offer_or_market_is_dropped_and_closest_comes_first(self):
        out = cc.apply_verdicts(CANDIDATES, [
            {"domain": "pos-suite.com", "same_offer": False, "same_market": True, "match": 90},
            {"domain": "store-b.com", "same_offer": True, "same_market": True, "match": 60},
            {"domain": "www.store-a.com", "same_offer": True, "same_market": True, "match": 95, "sells": "online store builder"},
        ])
        self.assertEqual([c["domain"] for c in out], ["store-a.com", "store-b.com", "unread.com"])
        self.assertEqual(out[0]["sells"], "online store builder")

    def test_other_market_is_dropped(self):
        out = cc.apply_verdicts(CANDIDATES[1:3], [{"domain": "store-b.com", "same_offer": True, "same_market": False, "match": 80}])
        self.assertEqual([c["domain"] for c in out], ["store-a.com"])

    def test_page_summary_reads_title_description_and_text_not_scripts(self):
        text = cc.page_summary('<html><head><title>Shop &amp; Co</title><meta name="description" content="We\'re a store builder"></head>'
                               "<body><script>var hidden=1</script><h1>Open your shop</h1></body></html>")
        self.assertIn("Title: Shop & Co", text)
        self.assertIn("We're a store builder", text)
        self.assertIn("Open your shop", text)
        self.assertNotIn("hidden", text)


class CheckAndRank(unittest.IsolatedAsyncioTestCase):
    async def _run(self, ask):
        with mock.patch.object(cc, "_fetch_summary", mock.AsyncMock(return_value="Title: x")):
            return await cc.check_and_rank(CANDIDATES, {"description": "store builder"}, ask)

    async def test_failed_check_keeps_the_search_results(self):
        self.assertEqual(await self._run(mock.AsyncMock(side_effect=RuntimeError("down"))), CANDIDATES)
        self.assertEqual(await self._run(mock.AsyncMock(return_value=None)), CANDIDATES)

    async def test_rejecting_everything_keeps_the_search_results(self):
        verdicts = [{"domain": c["domain"], "same_offer": False} for c in CANDIDATES]
        self.assertEqual(await self._run(mock.AsyncMock(return_value={"results": verdicts})), CANDIDATES)


if __name__ == "__main__":
    unittest.main()

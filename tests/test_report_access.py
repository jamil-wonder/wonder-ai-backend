"""E3: a shared report link works logged-out, lasts 30 days, can be revoked, and exposes only that business."""
import unittest
from datetime import datetime, timedelta
from unittest import mock

from fastapi import HTTPException

from tests.test_scan_run import FakeCol, ObjectId, main


class Biz(FakeCol):
    async def update_one(self, q, upd, **kw):
        d = await self.find_one(q)
        if not d:
            return mock.Mock(matched_count=0)
        for k, v in (upd.get("$set") or {}).items():
            d[k] = v
        for k in (upd.get("$unset") or {}):
            d.pop(k, None)
        return mock.Mock(matched_count=1)


class ReportAccess(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bid = ObjectId()
        self.biz = Biz([{"_id": self.bid, "user_id": "u1", "businessName": "Cornus", "url": "cornus.co.uk", "user_email": "secret@owner.com",
                         "latest_wonder_score": 54, "wonder_scores": []}])
        for p in (mock.patch.object(main, "businesses_col", self.biz), mock.patch.object(main, "phase5_jobs_col", None)):
            p.start()
            self.addCleanup(p.stop)
        self.owner = {"id": "u1"}

    async def _share(self):
        return await main.api_reports_share_link(main.ReportShareLinkRequest(business_id=str(self.bid)), self.owner)

    async def test_link_works_without_any_login_and_shows_only_report_data(self):
        link = await self._share()
        out = await main.api_public_report(link["token"])          # no user passed: logged out
        self.assertEqual(out["businessName"], "Cornus")
        text = repr(out).lower()
        for secret in ("secret@owner.com", "u1", "user_id", "user_email", "hashed_password"):
            self.assertNotIn(secret, text)

    async def test_same_link_is_returned_and_it_lasts_30_days(self):
        a, b = await self._share(), await self._share()
        self.assertEqual(a["token"], b["token"])
        days = (datetime.fromisoformat(a["expires_at"].rstrip("Z")) - datetime.utcnow()).days
        self.assertIn(days, (29, 30))

    async def test_expired_link_is_gone_and_sharing_again_makes_a_new_one(self):
        link = await self._share()
        self.biz.docs[0]["report_share_token_created_at"] = (datetime.utcnow() - timedelta(days=31)).isoformat() + "Z"
        with self.assertRaises(HTTPException) as cm:
            await main.api_public_report(link["token"])
        self.assertEqual(cm.exception.status_code, 410)
        self.assertFalse((await main.api_reports_share_link_status(str(self.bid), self.owner))["active"])
        fresh = await self._share()
        self.assertNotEqual(fresh["token"], link["token"])
        self.assertEqual((await main.api_public_report(fresh["token"]))["businessName"], "Cornus")
        with self.assertRaises(HTTPException) as cm:
            await main.api_public_report(link["token"])
        self.assertEqual(cm.exception.status_code, 404)

    async def test_revoke_stops_the_link_at_once(self):
        link = await self._share()
        self.assertTrue((await main.api_reports_share_link_status(str(self.bid), self.owner))["active"])
        await main.api_reports_revoke_link(main.ReportShareLinkRequest(business_id=str(self.bid)), self.owner)
        with self.assertRaises(HTTPException) as cm:
            await main.api_public_report(link["token"])
        self.assertEqual(cm.exception.status_code, 404)
        self.assertFalse((await main.api_reports_share_link_status(str(self.bid), self.owner))["active"])

    async def test_only_the_owner_can_revoke_or_see_status(self):
        await self._share()
        stranger = {"id": "u2"}
        with self.assertRaises(HTTPException) as cm:
            await main.api_reports_revoke_link(main.ReportShareLinkRequest(business_id=str(self.bid)), stranger)
        self.assertEqual(cm.exception.status_code, 404)
        with self.assertRaises(HTTPException):
            await main.api_reports_share_link_status(str(self.bid), stranger)
        self.assertIn("report_share_token", self.biz.docs[0])

    async def test_a_link_made_before_expiry_existed_starts_its_30_days_on_first_use(self):
        self.biz.docs[0]["report_share_token"] = "legacy-token"
        await main.api_public_report("legacy-token")
        self.assertIn("report_share_token_created_at", self.biz.docs[0])

    async def test_only_measured_competitor_scores_appear_on_a_shared_report(self):
        self.biz.docs[0]["systemCompetitors"] = [
            {"domain": "old.com", "name": "Old", "score": 100},                                   # an estimate stored earlier
            {"domain": "new.com", "name": "New", "score": 20, "score_basis": "measured"},
        ]
        link = await self._share()
        out = await main.api_public_report(link["token"])
        self.assertEqual([c["domain"] for c in out["competitors"]], ["new.com"])
        self.assertEqual(out["competitorAverage"], 20)

    async def test_report_is_branded_with_the_business(self):
        self.biz.docs[0]["logo_url"] = "https://cornus.co.uk/logo.png"
        out = await main.api_public_report((await self._share())["token"])
        self.assertEqual((out["logoUrl"], out["websiteUrl"], out["businessName"]), ("https://cornus.co.uk/logo.png", "cornus.co.uk", "Cornus"))

    async def test_unknown_token_is_404(self):
        with self.assertRaises(HTTPException) as cm:
            await main.api_public_report("nope")
        self.assertEqual(cm.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()

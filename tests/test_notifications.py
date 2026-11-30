"""J10: notifications - what triggers them, that they are stored once, and the unread count."""
import unittest
from unittest import mock

import notifications as n
from tests.test_scan_run import FakeCol, ObjectId, main


class Builders(unittest.TestCase):
    def test_score_move_needs_more_than_five_points(self):
        self.assertIsNone(n.score_moved("Cornus", 40, 45))        # exactly 5: not enough
        self.assertIsNone(n.score_moved("Cornus", 40, None))
        up = n.score_moved("Cornus", 40, 46)
        self.assertEqual(up["type"], "score_moved")
        self.assertIn("up 6", up["title"])
        self.assertIn("down 10", n.score_moved("Cornus", 50, 40)["title"])

    def test_overtakers(self):
        prev = [{"domain": "me.com", "score": 50, "isUser": True}, {"domain": "a.com", "name": "A", "score": 40}, {"domain": "b.com", "name": "B", "score": 70}]
        cur = [{"domain": "me.com", "score": 50, "isUser": True}, {"domain": "a.com", "name": "A", "score": 60}, {"domain": "b.com", "name": "B", "score": 75}]
        self.assertEqual(n.overtakers(prev, cur), ["A"])          # B was already ahead
        self.assertEqual(n.overtakers(prev, prev), [])
        self.assertEqual(n.overtakers(None, cur), [])
        self.assertIsNone(n.competitor_overtook("Me", []))
        self.assertIn("A and 1 more", n.competitor_overtook("Me", ["A", "B"])["body"])

    def test_scan_complete_and_blogs_wording(self):
        self.assertIn("33/100", n.scan_complete("Cornus", 33.2)["body"])
        self.assertEqual(n.scan_complete("Cornus", None)["title"], "Website scan complete")
        self.assertIn("2 new drafts", n.blogs_ready("Cornus", 2)["body"])
        self.assertIn("1 new draft ", n.blogs_ready("Cornus", 1)["body"])


class IdCol(FakeCol):
    async def insert_one(self, doc):
        doc.setdefault("_id", ObjectId())
        self.docs.append(doc)


class Emission(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bid = ObjectId()
        self.biz = FakeCol([{"_id": self.bid, "businessName": "Cornus", "wonder_scores": [{"run_id": "old", "score": 30}]}])
        self.runs = FakeCol()
        self.jobs = FakeCol()
        self.notes = IdCol()
        for p in (
            mock.patch.object(main, "businesses_col", self.biz),
            mock.patch.object(main, "scan_runs_col", self.runs),
            mock.patch.object(main, "phase5_jobs_col", self.jobs),
            mock.patch.object(main, "notifications_col", self.notes),
        ):
            p.start()
            self.addCleanup(p.stop)

    async def _finish_run(self, technical=80, rate=50):
        rid = await main._scan_run_create(business_id=str(self.bid), user_id="u1", url="x.com", trigger="manual_analyzer", legs=["crawl", "tracker"])
        await main._scan_run_set_leg(rid, "crawl", "ok", score=technical)
        await main._scan_run_set_leg(rid, "tracker", "ok", mention_rate=rate, job_id="j2")
        await main._scan_run_finalize(rid)
        return rid

    async def test_complete_run_with_big_move_stores_both(self):
        await self._finish_run()
        types = sorted(d["type"] for d in self.notes.docs)
        self.assertEqual(types, ["scan_complete", "score_moved"])
        self.assertTrue(all(d["read_at"] is None and d["user_id"] == "u1" for d in self.notes.docs))

    async def test_small_move_only_scan_complete(self):
        self.biz.docs[0]["wonder_scores"] = [{"run_id": "old", "score": 52}]
        await self._finish_run()
        self.assertEqual([d["type"] for d in self.notes.docs], ["scan_complete"])

    async def test_same_run_is_never_notified_twice(self):
        rid = await self._finish_run()
        await main._scan_run_finalize(rid)
        self.assertEqual(len([d for d in self.notes.docs if d["type"] == "scan_complete"]), 1)

    async def test_two_runs_on_the_same_day_leave_one_history_point(self):
        self.biz.docs[0]["wonder_scores"] = []
        await self._finish_run(rate=40)
        await self._finish_run(rate=60)
        self.assertEqual(len(self.biz.docs[0]["wonder_scores"]), 1)          # the later run replaced the first
        self.assertEqual(self.biz.docs[0]["wonder_scores"][0]["inputs"]["mention_rate"], 60)

    async def test_failed_run_sends_nothing(self):
        rid = await main._scan_run_create(business_id=str(self.bid), user_id="u1", url="x.com", trigger="manual_analyzer", legs=["crawl"])
        await main._scan_run_set_leg(rid, "crawl", "failed", error="x")
        await main._scan_run_finalize(rid)
        self.assertEqual(self.notes.docs, [])

    async def test_competitor_overtaking_is_noticed(self):
        self.jobs.docs += [
            {"job_id": "j1", "business_id": str(self.bid), "job_type": "core", "model": "multi", "status": "completed", "created_at": "2026-10-01",
             "deep_competitors": [{"domain": "x.com", "score": 50, "confidence": "target"}, {"domain": "a.com", "name": "Rival", "score": 40}]},
            {"job_id": "j2", "business_id": str(self.bid), "job_type": "core", "model": "multi", "status": "completed", "created_at": "2026-10-08",
             "deep_competitors": [{"domain": "x.com", "score": 50, "confidence": "target"}, {"domain": "a.com", "name": "Rival", "score": 62}]},
        ]
        await self._finish_run()
        over = [d for d in self.notes.docs if d["type"] == "competitor_overtook"]
        self.assertEqual(len(over), 1)
        self.assertIn("Rival", over[0]["body"])


class Api(unittest.IsolatedAsyncioTestCase):
    async def test_list_is_last_ten_with_real_unread_count_and_mark_read(self):
        class Cursor:
            def __init__(self, docs): self.docs = docs
            def sort(self, key, direction): self.docs = sorted(self.docs, key=lambda d: d[key], reverse=direction == -1); return self
            def limit(self, k): self.docs = self.docs[:k]; return self
            def __aiter__(self):
                async def gen():
                    for d in self.docs: yield d
                return gen()

        class Col(IdCol):
            def find(self, q, *a, **k): return Cursor([d for d in self.docs if self._match(d, q)])
            async def update_many(self, q, upd, **kw):
                for d in [d for d in self.docs if all(d.get(k) == v if not isinstance(v, dict) else d.get(k) in v["$in"] for k, v in q.items())]:
                    d.update(upd["$set"])

        from datetime import datetime, timedelta
        col = Col([{"_id": ObjectId(), "user_id": "u1", "type": "scan_complete", "title": f"t{i}", "created_at": datetime(2026, 10, 1) + timedelta(days=i), "read_at": None} for i in range(12)]
                  + [{"_id": ObjectId(), "user_id": "other", "type": "x", "title": "no", "created_at": datetime(2026, 10, 1), "read_at": None}])
        with mock.patch.object(main, "notifications_col", col):
            out = await main.api_notifications({"id": "u1"})
            self.assertEqual(len(out["items"]), 10)
            self.assertEqual(out["unread"], 12)             # all of this user's, not a fixed number
            self.assertEqual(out["items"][0]["title"], "t11")  # newest first
            first = out["items"][0]["id"]
            res = await main.api_notifications_read(main.NotificationsReadRequest(ids=[first]), {"id": "u1"})
            self.assertEqual(res["unread"], 11)
            res = await main.api_notifications_read(main.NotificationsReadRequest(all=True), {"id": "u1"})
            self.assertEqual(res["unread"], 0)
            self.assertIsNone(col.docs[-1]["read_at"])      # another user's is untouched


if __name__ == "__main__":
    unittest.main()

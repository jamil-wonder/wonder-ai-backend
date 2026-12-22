import unittest
from datetime import datetime, timedelta
from unittest import mock

import main


class Col:
    def __init__(self, docs): self.docs = docs
    def find(self, query, projection=None):
        outer = self
        class It:
            def __aiter__(s):
                s.rows = [d for d in outer.docs if outer._match(d, query)]
                s.i = 0
                return s
            async def __anext__(s):
                if s.i >= len(s.rows): raise StopAsyncIteration
                s.i += 1
                return s.rows[s.i - 1]
        return It()
    @staticmethod
    def _match(d, q):
        for k, v in q.items():
            if isinstance(v, dict) and "$lt" in v:
                if not d.get(k, "") < v["$lt"]: return False
            elif d.get(k) != v: return False
        return True
    async def delete_many(self, q): pass
    async def delete_one(self, q):
        self.docs[:] = [d for d in self.docs if d["_id"] != q["_id"]]


class GuestCleanup(unittest.IsolatedAsyncioTestCase):
    async def test_only_old_guests_are_removed(self):
        now = datetime(2026, 12, 20)
        old = (now - timedelta(days=9)).isoformat()
        new = (now - timedelta(days=1)).isoformat()
        users = Col([
            {"_id": "g_old", "is_guest": True, "created_at": old},
            {"_id": "g_new", "is_guest": True, "created_at": new},
            {"_id": "real_old", "is_guest": False, "created_at": old},
            {"_id": "real_old2", "created_at": old},
        ])
        others = {name: None for name in main.account_delete.OWNED}  # other tests may leave fakes behind
        with mock.patch.multiple(main, users_col=users, businesses_col=Col([]), **others):
            removed = await main._delete_abandoned_guests(now)
        self.assertEqual(removed, 1)
        self.assertEqual(sorted(d["_id"] for d in users.docs), ["g_new", "real_old", "real_old2"])


if __name__ == "__main__":
    unittest.main()

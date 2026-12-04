"""Deleting an account touches only that owner's records."""
import asyncio
import unittest

from agents import account_delete


class Fake:
    def __init__(self, log, name, rows=()):
        self.log, self.name, self.rows = log, name, list(rows)

    def find(self, query, projection=None):
        async def gen():
            for row in self.rows:
                yield row
        return gen()

    async def delete_many(self, query):
        self.log.append((self.name, query))

    async def delete_one(self, query):
        self.log.append((self.name, query))


class DeleteAccount(unittest.TestCase):
    def test_every_delete_is_scoped_to_the_owner_and_the_user_goes_last(self):
        log = []
        cols = {n: Fake(log, n) for n in [*account_delete.OWNED, "users_col"]}
        cols["businesses_col"] = Fake(log, "businesses_col", [{"_id": "b1"}])
        asyncio.run(account_delete.delete_account(cols, "u1", "key1"))
        self.assertEqual(log[-1], ("users_col", {"_id": "key1"}))
        self.assertEqual(log[-2], ("businesses_col", {"user_id": "u1"}))
        for _, query in log[:-2]:
            self.assertEqual(query, {"$or": [{"user_id": "u1"}, {"business_id": {"$in": ["b1"]}}]})

    def test_never_runs_without_a_user(self):
        with self.assertRaises(ValueError):
            asyncio.run(account_delete.delete_account({}, "", None))


if __name__ == "__main__":
    unittest.main()

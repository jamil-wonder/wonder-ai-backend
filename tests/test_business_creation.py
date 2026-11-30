"""Only the setup flow adds a business: a scan or check of an unknown website must not."""
import unittest
from unittest import mock

import main

USER = {"id": "u1", "email": "a@b.co"}


def store():
    return mock.Mock(
        find_one=mock.AsyncMock(return_value=None),
        count_documents=mock.AsyncMock(return_value=0),
        update_one=mock.AsyncMock(),
        find_one_and_update=mock.AsyncMock(return_value={"_id": "new"}),
    )


class Creation(unittest.IsolatedAsyncioTestCase):
    async def test_an_unknown_website_is_not_saved_by_default(self):
        col = store()
        with mock.patch.object(main, "businesses_col", col):
            out = await main._upsert_user_business(current_user=USER, url="https://new.example/")
        self.assertIsNone(out)
        col.find_one_and_update.assert_not_awaited()

    async def test_the_setup_save_may_create_it(self):
        col = store()
        with mock.patch.object(main, "businesses_col", col):
            await main._upsert_user_business(current_user=USER, url="https://new.example/", allow_create=True)
        col.find_one_and_update.assert_awaited()

    async def test_a_stale_id_updates_the_saved_website_instead_of_copying_it(self):
        saved = {"_id": "kept", "user_id": "u1", "normalized_domain": "new.example"}
        col = store()
        col.find_one = mock.AsyncMock(side_effect=lambda q, *a, **k: None if "_id" in q else saved)
        with mock.patch.object(main, "businesses_col", col):
            await main._upsert_user_business(current_user=USER, url="https://new.example/", business_id="6b0d9d109f9cb293466d168c")
        self.assertEqual(col.find_one_and_update.await_args.args[0], {"_id": "kept", "user_id": "u1"})


if __name__ == "__main__":
    unittest.main()

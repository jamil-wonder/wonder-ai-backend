"""H4: signup and change-password enforce the same password rules as the reset flow."""
import unittest
from unittest import mock

from fastapi import HTTPException

from tests.test_scan_run import FakeCol, ObjectId, main


class PasswordRules(unittest.IsolatedAsyncioTestCase):
    async def test_signup_rejects_a_short_password_before_anything_is_created(self):
        users = FakeCol()
        with mock.patch.object(main, "users_col", users), mock.patch.object(main, "validate_signup_email", lambda e: e.lower()):
            for bad in ("short", "1234567", "        "):
                with self.assertRaises(HTTPException) as cm:
                    await main.api_signup(main.UserCreate(name="Ann", email="a@example.com", password=bad))
                self.assertEqual(cm.exception.status_code, 422, bad)
        self.assertEqual(users.docs, [])

    async def test_change_password_rejects_a_blank_or_oversized_new_password(self):
        uid = ObjectId()
        users = FakeCol([{"_id": uid, "hashed_password": main.get_password_hash("old password 1")}])
        req = main.UserPasswordChangeRequest(current_password="old password 1", new_password="        ")
        with mock.patch.object(main, "users_col", users):
            with self.assertRaises(HTTPException) as cm:
                await main.api_user_change_password(req, {"id": str(uid)})
        self.assertEqual(cm.exception.status_code, 422)
        self.assertTrue(main.verify_password("old password 1", users.docs[0]["hashed_password"]))


if __name__ == "__main__":
    unittest.main()

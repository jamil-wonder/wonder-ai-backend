"""H3: forgot / reset password - token rules and the three endpoints, against an in-memory database."""
import asyncio
import unittest
from datetime import datetime, timedelta
from unittest import mock

import password_reset as pr
from tests.test_scan_run import FakeCol, main, ObjectId  # noqa: E402

from fastapi import HTTPException  # noqa: E402


class IdCol(FakeCol):
    async def insert_one(self, doc):
        doc.setdefault("_id", ObjectId())
        self.docs.append(doc)


class TokenRules(unittest.TestCase):
    def test_token_is_stored_as_a_hash_and_differs_each_time(self):
        t1, h1 = pr.new_token()
        t2, _ = pr.new_token()
        self.assertNotEqual(t1, t2)
        self.assertNotEqual(t1, h1)
        self.assertEqual(h1, pr.hash_token(t1))

    def test_states(self):
        now = datetime(2026, 10, 15, 12, 0)
        ok = {"expires_at": now + timedelta(minutes=5), "used_at": None}
        self.assertEqual(pr.token_state(ok, now), "ok")
        self.assertEqual(pr.token_state(None, now), "missing")
        self.assertEqual(pr.token_state({**ok, "used_at": now}, now), "used")
        self.assertEqual(pr.token_state({**ok, "expires_at": now - timedelta(seconds=1)}, now), "expired")

    def test_password_rules(self):
        self.assertTrue(pr.password_problem("short"))
        self.assertTrue(pr.password_problem("x" * 73))
        self.assertTrue(pr.password_problem("        "))
        self.assertEqual(pr.password_problem("a good password"), "")


class Endpoints(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.uid = ObjectId()
        self.users = IdCol([{"_id": self.uid, "email": "a@b.com", "name": "Ann", "hashed_password": "old"}])
        self.resets = IdCol()
        self.sent = []

        async def fake_send(to, subject, html, text):
            self.sent.append((to, text))
            return True

        for p in (
            mock.patch.object(main, "users_col", self.users),
            mock.patch.object(main, "password_resets_col", self.resets),
            mock.patch.object(main, "send_email", fake_send),
        ):
            p.start()
            self.addCleanup(p.stop)

    async def _ask(self, email="a@b.com"):
        out = await main.api_forgot_password(main.ForgotPasswordRequest(email=email))
        await asyncio.sleep(0.05)  # the email is sent in the background
        return out

    def _token_from_email(self):
        return self.sent[-1][1].split("token=")[1].split()[0]

    async def test_same_answer_for_known_and_unknown_email(self):
        known = await self._ask("a@b.com")
        unknown = await self._ask("nobody@x.com")
        self.assertEqual(known, unknown)
        self.assertEqual(len(self.sent), 1)

    async def test_stored_hashed_with_one_hour_expiry(self):
        await self._ask()
        token = self._token_from_email()
        doc = self.resets.docs[0]
        self.assertNotIn(token, doc.values())
        self.assertEqual(doc["token_hash"], pr.hash_token(token))
        self.assertEqual(doc["expires_at"] - doc["created_at"], timedelta(minutes=60))

    async def test_reset_works_once_only(self):
        await self._ask()
        token = self._token_from_email()
        chk = await main.api_reset_check(main.ResetCheckRequest(token=token))
        self.assertTrue(chk["valid"])
        await main.api_reset_password(main.ResetPasswordRequest(token=token, password="brand new pass"))
        self.assertNotEqual(self.users.docs[0]["hashed_password"], "old")
        self.assertTrue(main.verify_password("brand new pass", self.users.docs[0]["hashed_password"]))
        with self.assertRaises(HTTPException) as cm:
            await main.api_reset_password(main.ResetPasswordRequest(token=token, password="another pass 1"))
        self.assertEqual(cm.exception.status_code, 400)

    async def test_only_newest_link_works(self):
        await self._ask()
        first = self._token_from_email()
        await self._ask()
        second = self._token_from_email()
        self.assertFalse((await main.api_reset_check(main.ResetCheckRequest(token=first)))["valid"])
        self.assertTrue((await main.api_reset_check(main.ResetCheckRequest(token=second)))["valid"])

    async def test_expired_link_is_refused(self):
        await self._ask()
        token = self._token_from_email()
        self.resets.docs[0]["expires_at"] = datetime.utcnow() - timedelta(minutes=1)
        with self.assertRaises(HTTPException) as cm:
            await main.api_reset_password(main.ResetPasswordRequest(token=token, password="brand new pass"))
        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(self.users.docs[0]["hashed_password"], "old")

    async def test_weak_password_is_422_and_keeps_the_link_usable(self):
        await self._ask()
        token = self._token_from_email()
        with self.assertRaises(HTTPException) as cm:
            await main.api_reset_password(main.ResetPasswordRequest(token=token, password="short"))
        self.assertEqual(cm.exception.status_code, 422)
        self.assertTrue((await main.api_reset_check(main.ResetCheckRequest(token=token)))["valid"])

    async def test_garbage_token_is_refused(self):
        with self.assertRaises(HTTPException) as cm:
            await main.api_reset_password(main.ResetPasswordRequest(token="nope", password="brand new pass"))
        self.assertEqual(cm.exception.status_code, 400)

    async def test_five_requests_per_hour(self):
        for _ in range(7):
            await self._ask()
        self.assertEqual(len(self.sent), pr.MAX_REQUESTS_PER_HOUR)


if __name__ == "__main__":
    unittest.main()

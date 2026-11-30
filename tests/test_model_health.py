import unittest
from datetime import datetime
from unittest import mock

from utils import model_health as mh


class ClassifyTests(unittest.TestCase):
    def test_common_provider_errors_get_a_plain_cause(self):
        cases = {
            "HTTP 401: Incorrect API key provided": "key",
            "429 RESOURCE_EXHAUSTED rate limit": "rate_limit",
            "You exceeded your current quota, please check your plan and billing": "quota",
            "ServerError 503 UNAVAILABLE The model is overloaded": "outage",
            "HTTP 404: model_not_found": "model",
            "Timed out waiting for the model.": "timeout",
            "something odd": "other",
        }
        for text, kind in cases.items():
            self.assertEqual(mh.classify_error(text)["kind"], kind, text)
        self.assertEqual(mh.classify_error("")["kind"], "none")

    def test_keys_are_scrubbed_from_error_text(self):
        out = mh.scrub("bad key sk-abcdef123456 and AIzaSyA1234567890abcdefg and pplx-abcdefgh12")
        self.assertNotIn("abcdef123456", out)
        self.assertNotIn("AIzaSy", out)
        self.assertNotIn("pplx-abc", out)


class StatusTests(unittest.TestCase):
    def test_live_status(self):
        ok = {"ok": True, "seconds": 2}
        self.assertEqual(mh.live_status(False, None, None), "off")
        self.assertEqual(mh.live_status(True, None, None), "unchecked")
        self.assertEqual(mh.live_status(True, {"ok": False}, None), "down")
        self.assertEqual(mh.live_status(True, ok, {"ok": False, "seconds": 3}), "degraded")
        self.assertEqual(mh.live_status(True, {"ok": True, "seconds": 20}, None), "slow")
        self.assertEqual(mh.live_status(True, ok, {"ok": True, "seconds": 3}), "running")

    def test_recent_failures_downgrade_a_working_model(self):
        self.assertEqual(mh.overall_status("running", 0.0, 80), "running")
        self.assertEqual(mh.overall_status("running", 0.2, 80), "degraded")
        self.assertEqual(mh.overall_status("running", 0.5, 80), "degraded")
        self.assertEqual(mh.overall_status("running", 0.5, 4), "running")      # too few answers to judge
        self.assertEqual(mh.overall_status("down", 0.0, 80), "down")


class HistoryTests(unittest.TestCase):
    def test_counts_answered_failed_and_the_last_error(self):
        jobs = [{"updated_at": datetime(2026, 11, 4, 10, 0), "results": {
            "q1": {"providers": {"gemini": {"fetch_status": "failed", "error": "429 RESOURCE_EXHAUSTED"}, "claude": {"fetch_status": "ok"}}},
            "q2": {"providers": {"gemini": {"fetch_status": "ok"}, "claude": {"fetch_status": "not_run"}}},
        }}]
        g = mh.provider_history(jobs, "gemini")
        self.assertEqual((g["answered"], g["failed"], g["fail_rate"]), (1, 1, 0.5))
        self.assertEqual(g["last_error_diagnosis"]["kind"], "rate_limit")
        c = mh.provider_history(jobs, "claude")
        self.assertEqual((c["answered"], c["failed"], c["not_run"]), (1, 0, 1))


class CardTests(unittest.TestCase):
    def test_card_for_an_unconfigured_model_is_off_and_never_leaks_a_key(self):
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
            card = mh.build_card("gemini", None, [])
        self.assertEqual(card["status"], "off")
        self.assertNotIn("AIza", str(card))


if __name__ == "__main__":
    unittest.main()

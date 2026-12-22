"""A score waits for all four AIs, and a held check is retried a limited number of times."""
import unittest
from datetime import datetime, timedelta

from agents.phase5 import held

NOW = datetime(2026, 12, 7, 12, 0)


def job(**kw):
    base = {"status": "incomplete", "scan_run_id": "r", "created_at": "2026-12-07T04:00:00Z",
            "updated_at": "2026-12-07T11:50:00Z", "auto_retries": 0,
            "run_health": {"incomplete_reason": "failed_answers", "models_unusable": ["claude"]}}
    return {**base, **kw}


class Held(unittest.TestCase):
    def test_retries_wait_longer_each_time_and_then_stop(self):
        self.assertTrue(held.retry_due(job(), NOW))
        self.assertFalse(held.retry_due(job(updated_at="2026-12-07T11:59:30Z"), NOW))
        self.assertFalse(held.retry_due(job(auto_retries=3), NOW))  # needs 15 minutes
        self.assertFalse(held.retry_due(job(auto_retries=len(held.RETRY_AFTER_MIN), updated_at="2026-12-07T01:00:00Z"), NOW))

    def test_old_manual_or_other_kinds_of_unfinished_checks_are_left_alone(self):
        self.assertFalse(held.retry_due(job(created_at="2026-12-04T04:00:00Z"), NOW))
        self.assertFalse(held.retry_due(job(scan_run_id=None), NOW))
        self.assertFalse(held.retry_due(job(run_health={"incomplete_reason": "citations_missing", "models_unusable": []}), NOW))
        self.assertFalse(held.retry_due(job(status="completed"), NOW))

    def test_what_the_customer_is_told(self):
        self.assertEqual(held.info(job(), NOW)["message"],
                         "Claude is running late. We're holding your score until it answers, and we'll keep trying. There's nothing you need to do.")
        two = job(status="running", run_health={"incomplete_reason": "failed_answers", "models_unusable": ["gemini", "claude"]})
        self.assertIn("Claude and Gemini are running late", held.info(two, NOW)["message"])
        self.assertIsNone(held.info(job(auto_retries=len(held.RETRY_AFTER_MIN)), NOW))

    def test_the_email_only_mentions_a_wait_of_hours(self):
        self.assertEqual(held.late_note(["claude"], "2026-12-07T04:00:00Z", "2026-12-07T05:00:00Z"), "")
        self.assertIn("Claude was late answering", held.late_note(["claude"], "2026-12-07T04:00:00Z", "2026-12-07T09:00:00Z"))
        self.assertEqual(held.late_note([], "2026-12-07T04:00:00Z", "2026-12-07T09:00:00Z"), "")


if __name__ == "__main__":
    unittest.main()

"""Home shows only what the stored scores and checks say."""
import unittest
from datetime import datetime

from agents.plan import home
from tests.test_monday_email import AFTER, BEFORE, job

NOW = datetime(2026, 12, 8, 9, 0)


def point(score, health, trigger="weekly", at="2026-12-07T04:30:00Z"):
    return {"score": score, "inputs": {"technical_score": health}, "trigger": trigger, "created_at": at}


class Home(unittest.TestCase):
    def test_nothing_until_there_is_a_scored_check(self):
        self.assertIsNone(home.summary([], None, None, [], NOW))

    def test_first_check_has_no_movement_and_no_monday_view(self):
        out = home.summary([point(80, 93, "first_run")], AFTER, None, [], NOW)
        self.assertEqual((out["score"], out["named"], out["total"], out["health"]), (80, 2, 3, 93))
        self.assertEqual((out["previous_score"], out["previous_named"], out["weekly"], out["work"]), (None, None, False, []))

    def test_a_weekly_check_shows_movement_and_what_finished_jobs_did(self):
        out = home.summary([point(62, 68), point(66, 71)], AFTER, BEFORE, [job("Add a stay page", ["q1"])], NOW)
        self.assertEqual((out["previous_score"], out["previous_health"], out["previous_place"], out["weekly"]), (62, 68, 2, True))
        self.assertTrue(out["work"][0]["won"])
        self.assertIn("stay in rye", out["work"][0]["detail"])

    def test_the_monday_view_is_only_for_a_recent_weekly_check(self):
        old = home.summary([point(62, 68), point(66, 71, at="2026-11-01T04:30:00Z")], AFTER, BEFORE, [], NOW)
        first_again = home.summary([point(62, 68), point(66, 71, "first_run")], AFTER, BEFORE, [], NOW)
        self.assertFalse(old["weekly"])
        self.assertFalse(first_again["weekly"])


if __name__ == "__main__":
    unittest.main()

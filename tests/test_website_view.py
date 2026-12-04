"""The website health total follows from the lines under it."""
import unittest

from agents.plan import website_view

SCRAPE = {
    "socialLinks": {"a": 1, "b": 2, "c": 3},
    "aiBotAccess": {"gptbot": True, "claudebot": False},
    "scores": {
        "total": 93,
        "coreIdentity": {"businessName": 8, "description": 9, "logo": 4, "language": 4},
        "contact": {"phone": 10, "email": 7, "address": 8},
        "operating": {"hoursVisible": 8, "hoursStructured": 7},
        "trust": {"socialLinks": 6, "booking": 7},
        "schema": {"total": 5, "hasLocalBusinessType": False},
        "technical": {"ssl": 3, "mobile": 2, "canonical": 2, "sitemap": 2, "robots": 1},
    },
}


class WebsitePage(unittest.TestCase):
    def test_the_points_missing_from_the_lines_add_up_to_the_total(self):
        out = website_view.view(SCRAPE, [{"id": "website:local-schema"}], [{"key": "website:robots"}])
        self.assertEqual(100 - sum(l["points"] for l in out["lines"]), out["health"])
        by = {l["key"]: l for l in out["lines"]}
        self.assertEqual((by["schema"]["points"], by["schema"]["tag"]), (5, "plan"))
        self.assertEqual((by["social"]["points"], by["social"]["tag"]), (2, ""))
        self.assertEqual((by["bots"]["ok"], by["bots"]["tag"]), (False, "coming"))

    def test_old_or_failed_checks_list_nothing_they_cannot_show(self):
        self.assertEqual(website_view.view({"scores": {"total": 70, "coreIdentity": {"total": 88}}}, [], []),
                         {"health": 70, "lines": [], "detailed": False})
        self.assertIsNone(website_view.view({"fetch": {"ok": False}, "scores": {"total": 10}}, [], [])["health"])


if __name__ == "__main__":
    unittest.main()

"""L3: blogs carry today's date and never an old year."""
import unittest
from datetime import datetime

from blog_dates import date_prompt_block, fix_blog_dates, fix_year_in_text, past_years_in

NOW = datetime(2026, 10, 15)


class Dates(unittest.TestCase):
    def test_prompt_states_today(self):
        block = date_prompt_block(NOW)
        self.assertIn("15 October 2026", block)
        self.assertIn("current year is 2026", block)

    def test_recent_past_year_becomes_current(self):
        self.assertEqual(fix_year_in_text("Best Restaurants in Leeds 2024", NOW), ("Best Restaurants in Leeds 2026", ["2024"]))
        self.assertEqual(fix_year_in_text("Guide for 2026", NOW)[1], [])

    def test_old_or_future_years_and_numbers_are_left_alone(self):
        self.assertEqual(fix_year_in_text("Founded in 1998, open since 2005", NOW)[0], "Founded in 1998, open since 2005")
        self.assertEqual(fix_year_in_text("Plans for 2027", NOW)[1], [])
        self.assertEqual(fix_year_in_text("Order 20245 and 2024-25 season", NOW)[1], [])

    def test_blog_title_meta_slug_and_headings_are_fixed(self):
        sections = [{"id": "s1", "label": "Top picks 2023", "heading": "Our favourites for 2023", "content": "Text about 2023 trends."}]
        out = fix_blog_dates("Best Cafes 2023", "Best Cafes 2023 | Cornus", "best-cafes-2023", sections, NOW)
        self.assertEqual(out["title"], "Best Cafes 2026")
        self.assertEqual(out["metaTitle"], "Best Cafes 2026 | Cornus")
        self.assertEqual(out["slug"], "best-cafes-2026")
        self.assertEqual(out["sections"][0]["heading"], "Our favourites for 2026")
        # the body is not rewritten - the owner is told instead
        self.assertIn("2023 trends", out["sections"][0]["content"])
        self.assertTrue(any("2023" in n and "Confirm" in n for n in out["notes"]))
        self.assertTrue(any("changed to 2026" in n for n in out["notes"]))

    def test_clean_draft_has_no_notes(self):
        out = fix_blog_dates("Best Cafes in Leeds", "Best Cafes", "best-cafes", [{"heading": "Intro", "content": "Hello."}], NOW)
        self.assertEqual(out["notes"], [])
        self.assertEqual(past_years_in("nothing here", NOW), [])


if __name__ == "__main__":
    unittest.main()

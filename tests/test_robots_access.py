"""A wrong "AI crawlers are blocked" warning must never become a plan job."""
import unittest

from scraping.scraper import _parse_robots_txt_bot_access as access


def robots(*lines: str) -> str:
    return chr(10).join(lines)


class Robots(unittest.TestCase):
    def test_empty_disallow_allows_everything(self):
        self.assertTrue(all(access(robots("User-agent: *", "Disallow:")).values()))

    def test_root_disallow_blocks(self):
        self.assertFalse(any(access(robots("User-agent: *", "Disallow: /")).values()))

    def test_one_named_bot_blocked(self):
        out = access(robots("User-agent: GPTBot", "Disallow: /", "", "User-agent: *", "Disallow:"))
        self.assertEqual(out, {"gptbot": False, "claudebot": True, "perplexitybot": True})


if __name__ == "__main__":
    unittest.main()

"""The first-score email says only what the check found."""
import unittest

from agents.plan import score_email


def make(**kw):
    args = dict(name="Sam Hart", business_name="Ember & Oak", score=61.6, named=13, total=20,
                first_job="Say you have rooms on your home page", plan_url="https://a/plan", settings_url="https://a/s")
    args.update(kw)
    return score_email.build(**args)


class ScoreEmail(unittest.TestCase):
    def test_numbers_and_first_job(self):
        subject, html, text = make()
        self.assertEqual(subject, "Your Wonderscore is ready: 62 out of 100")
        self.assertIn("AI named you in 13 of your 20 questions. That leaves 7 where it sent customers somewhere else.", text)
        self.assertIn("The first thing to fix: say you have rooms on your home page. It's first in your plan.", text)
        self.assertIn("Hi Sam,", text)
        self.assertIn("Ember &amp; Oak", html)

    def test_no_plan_yet_and_named_everywhere(self):
        _, html, text = make(first_job="", named=20, name="")
        self.assertNotIn("first thing to fix", text)
        self.assertIn("It named you in every one.", text)
        self.assertTrue(text.startswith("Hi,"))


if __name__ == "__main__":
    unittest.main()

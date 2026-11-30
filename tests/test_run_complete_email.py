import unittest

import main


class RunCompleteEmailTests(unittest.TestCase):
    def test_run_complete_email_names_the_score_and_links_back(self):
        html, text = main._build_run_complete_email("Sam", "Cafe Rio", 72, "https://app.example/overview")
        self.assertIn("72/100", text)
        self.assertIn("https://app.example/overview", html)

    def test_run_complete_email_without_a_score_still_reads_correctly(self):
        _, text = main._build_run_complete_email("", "Cafe Rio", None, "https://x/overview")
        self.assertIn("has finished", text)
        self.assertNotIn("None", text)

    def test_welcome_email_has_login_link_sunday_and_a_human_reply(self):
        html, text = main._build_welcome_email("Sam", "https://app.example/overview")
        self.assertIn("https://app.example/overview", text)
        self.assertIn("Sunday", text)
        self.assertIn("reply to this email", text)


if __name__ == "__main__":
    unittest.main()

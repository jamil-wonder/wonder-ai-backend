import unittest

from agents.phase5.questions import accept_rewrite


class AcceptRewriteTests(unittest.TestCase):
    def test_branded_rewrite_must_keep_the_name(self):
        self.assertIsNotNone(accept_rewrite("Is Cafe Rio good?", "Is Cafe Rio actually any good?", "Cafe Rio", "", True))
        self.assertIsNone(accept_rewrite("Is Cafe Rio good?", "Is this cafe any good?", "Cafe Rio", "", True))

    def test_non_branded_rewrite_must_not_name_the_business(self):
        self.assertIsNone(accept_rewrite("Best cafe in Leeds?", "Is Cafe Rio the best in Leeds?", "Cafe Rio", "Leeds", False))

    def test_place_must_be_kept(self):
        self.assertIsNone(accept_rewrite("Best cafe in Leeds?", "Where can I get great coffee?", "Cafe Rio", "Leeds", False))
        self.assertEqual(accept_rewrite("Best cafe in Leeds?", "Where's a great cafe in Leeds?", "Cafe Rio", "Leeds", False), "Where's a great cafe in Leeds?")

    def test_must_be_a_question(self):
        self.assertIsNone(accept_rewrite("Best cafe in Leeds?", "Tell me about cafes in Leeds.", "Cafe Rio", "Leeds", False))


if __name__ == "__main__":
    unittest.main()

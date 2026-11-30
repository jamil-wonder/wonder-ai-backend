"""F6: Flesch reading ease with a band label."""
import unittest

from blog_readability import band_for, count_syllables, flesch_reading_ease, readability_of_sections

EASY = ("The cat sat on the mat. The dog ran to the park. We like to play. It is a fun day. " * 5)
HARD = ("Notwithstanding considerable organisational complexities, institutional stakeholders systematically "
        "operationalise multidimensional interdependencies throughout comprehensive implementation frameworks, "
        "necessitating extraordinarily sophisticated methodological considerations. " * 3)


class Readability(unittest.TestCase):
    def test_syllables(self):
        for word, n in [("cat", 1), ("water", 2), ("restaurant", 3), ("beautiful", 3), ("organisation", 5), ("the", 1)]:
            self.assertEqual(count_syllables(word), n, word)

    def test_easy_text_scores_high_and_hard_text_low(self):
        easy, hard = flesch_reading_ease(EASY), flesch_reading_ease(HARD)
        self.assertGreaterEqual(easy["score"], 80)
        self.assertIn(easy["band"], ("Easy", "Very easy"))
        self.assertLessEqual(hard["score"], 20)
        self.assertEqual(hard["band"], "Very difficult")

    def test_score_is_clamped_and_banded(self):
        self.assertTrue(0 <= flesch_reading_ease(EASY)["score"] <= 100)
        for score, band in [(95, "Very easy"), (85, "Easy"), (72, "Fairly easy"), (65, "Plain English"), (55, "Fairly difficult"), (40, "Difficult"), (10, "Very difficult")]:
            self.assertEqual(band_for(score), band)

    def test_too_little_text_gives_no_score(self):
        self.assertIsNone(flesch_reading_ease("Too short."))
        self.assertIsNone(readability_of_sections([]))

    def test_sections_are_scored_together_and_markdown_is_ignored(self):
        out = readability_of_sections([{"content": "## Heading\n\n" + EASY}, {"body": "**" + EASY + "**"}])
        self.assertIsNotNone(out)
        self.assertGreater(out["words"], 100)


if __name__ == "__main__":
    unittest.main()

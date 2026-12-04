"""Fixes from the five test checks of 4 Dec 2026."""
import unittest

from agents.phase5.questions import _content_words, near_duplicate
from agents.plan import engine

GALLIVANT_PAGE = ("Eat and drink Harry's Our French brasserie by the sea. Wellness and Yoga. We welcome dogs. "
                  "Rooms by the dunes at Camber Sands.")


class Fixes(unittest.TestCase):
    def test_near_duplicate_questions_are_dropped(self):
        ignore = _content_words("The Gallivant Camber", set())
        kept = ["Best boutique hotel in Camber for a relaxed couples' coastal break?", "What does The Gallivant offer as a boutique hotel in Camber?"]
        self.assertTrue(near_duplicate("Best boutique hotel in Camber for couples seeking a calm coastal break?", kept, ignore))
        self.assertFalse(near_duplicate("Does The Gallivant in Camber offer yoga as well as boutique accommodation?", kept, ignore))

    def test_an_offer_said_in_other_words_is_not_a_job(self):
        self.assertTrue(engine.says_offer(GALLIVANT_PAGE, "Restaurant dining at Harry's"))
        self.assertTrue(engine.says_offer(GALLIVANT_PAGE, "Yoga sessions"))
        self.assertFalse(engine.says_offer(GALLIVANT_PAGE, "Private dining for groups"))

    def test_national_papers_are_not_bonus_jobs_and_listings_come_first(self):
        gap = {"id": "q1", "text": "x", "lost": True, "sources": [("theguardian.com", "claude"), ("theguardian.com", "gemini"),
                                                                    ("timeout.com", "claude"), ("timeout.com", "gemini"),
                                                                    ("yell.com", "chatgpt"), ("yell.com", "claude")]}
        self.assertEqual([s["domain"] for s in engine.pick_sources([gap], set())], ["yell.com", "timeout.com"])


class CategoryGuess(unittest.TestCase):
    def test_bookshop_and_hotel_with_restaurant(self):
        from scraping.category import infer_category
        self.assertEqual(infer_category(schemas=[], soups=[], title="Five Leaves Bookshop | Nottingham's independent bookshop",
                                        description="Books, events and readings in the heart of Nottingham")[0], "Retail & Shopping")
        self.assertEqual(infer_category(schemas=[], soups=[], title="The Gallivant | Coastal Boutique Hotel near Rye",
                                        description="Rooms, a restaurant and brunch by the beach")[0], "Hotel & Hospitality")


if __name__ == "__main__":
    unittest.main()

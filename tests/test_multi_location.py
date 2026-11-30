import unittest

from agents.phase5.questions import spread_local_over_locations


class SpreadLocalTests(unittest.TestCase):
    LOCAL = [
        "Best cafe in Leeds?",
        "Where can I find a good brunch in Leeds?",
        "Which Leeds cafe has vegan options?",
        "Top rated coffee shop in Leeds?",
        "Best bakery cafe in Leeds?",
    ]

    def test_one_location_changes_nothing(self):
        self.assertEqual(spread_local_over_locations(self.LOCAL, "Leeds", []), self.LOCAL)

    def test_questions_are_split_round_robin_and_name_one_place_each(self):
        out = spread_local_over_locations(self.LOCAL, "Leeds", ["York", "Bradford"])
        places = ["Leeds", "York", "Bradford", "Leeds", "York"]
        for text, place in zip(out, places):
            self.assertIn(place, text)
            others = {"Leeds", "York", "Bradford"} - {place}
            self.assertFalse(any(o in text for o in others), text)

    def test_count_is_preserved(self):
        self.assertEqual(len(spread_local_over_locations(self.LOCAL, "Leeds", ["York"])), 5)

    def test_no_primary_means_no_change(self):
        self.assertEqual(spread_local_over_locations(self.LOCAL, "", ["York"]), self.LOCAL)


if __name__ == "__main__":
    unittest.main()

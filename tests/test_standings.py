"""The competitor comparison counts questions named in, the same way for everyone."""
import unittest

from agents.plan import standings


def ans(text="", mentioned=False, sources=()):
    return {"fetch_status": "ok", "mentioned": mentioned, "llm_response": text, "sources": list(sources)}


CHECK = {
    "market_ladder": {"measured": True, "rows": [
        {"domain": "you.example", "name": "You", "is_user": True, "score": 90},
        {"domain": "oak.example", "name": "Hollow Oak", "score": 10},
        {"domain": "copper.example", "name": "Copper Room", "score": 50},
    ]},
    "questions": [{"id": "q1", "text": "one"}, {"id": "q2", "text": "two"}, {"id": "q3", "text": "three"}],
    "results": {
        "q1": {"providers": {"chatgpt": ans("Try Hollow Oak.", mentioned=True)}},
        "q2": {"providers": {"chatgpt": ans("Hollow Oak is good.", sources=["timeout.com"]),
                             "claude": {"fetch_status": "failed", "llm_response": "Copper Room"}}},
        "q3": {"providers": {"chatgpt": ans("Somewhere else.", sources=["copper.example"])}},
    },
}


class Standings(unittest.TestCase):
    def test_ordered_by_questions_named_in(self):
        rows = standings.named_ladder(CHECK)["rows"]
        self.assertEqual([(r["name"], r["named"], r["total"]) for r in rows],
                         [("Hollow Oak", 2, 3), ("You", 1, 3), ("Copper Room", 1, 3)])

    def test_missed_lists_only_names_in_answers_that_arrived(self):
        rows = standings.named_ladder(CHECK)["rows"]
        out = standings.missed_to_rivals(CHECK, rows, [{"targets": [{"id": "q2"}]}])
        self.assertEqual([(q["id"], q["named"], q["job"], q["raw_sources"]) for q in out], [("q2", ["Hollow Oak"], 1, ["timeout.com"])])

    def test_nothing_without_a_measured_comparison(self):
        self.assertFalse(standings.named_ladder({"market_ladder": {"measured": False}})["measured"])


if __name__ == "__main__":
    unittest.main()

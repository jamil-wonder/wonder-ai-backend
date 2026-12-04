"""Past weeks claims a win only from the check that followed the job."""
import unittest

from agents.plan import past

Q = [{"id": "q1", "text": "best roast"}, {"id": "q2", "text": "rooms in rye"}]


def check(job_id, named):
    return {"job_id": job_id, "created_at": f"2026-11-{job_id}", "questions": Q, "results": {
        q["id"]: {"providers": {"chatgpt": {"fetch_status": "ok", "mentioned": q["id"] in named}}} for q in Q}}


class PastWeeks(unittest.TestCase):
    def test_weeks(self):
        checks = {"23": check("23", set()), "30": check("30", {"q2"})}
        plans = [
            {"check_job_id": "23", "jobs": [
                {"id": "a", "instruction": "Say rooms", "done_at": "x", "targets": [{"id": "q2"}]},
                {"id": "b", "instruction": "Roast page", "done_at": "x", "targets": [{"id": "q1"}]},
                {"id": "c", "instruction": "Fix hours"},
                {"id": "d", "instruction": "Guide"}]},
            {"check_job_id": "30", "jobs": [{"id": "c", "instruction": "Fix hours"}, {"id": "e", "instruction": "New", "done_at": "y"}]},
        ]
        now, first = past.weeks(plans, checks, {"23": 62.4, "30": 66})
        self.assertEqual((now["current"], now["score"], now["change"], now["done"]), (True, 66, 4, 1))
        self.assertEqual([j["result"] for j in now["jobs"]], ["Not started", "Done"])
        self.assertEqual((first["number"], first["change"]), (1, None))
        self.assertEqual([j["result"] for j in first["jobs"]], ["Won you 1 question", "Not picked up by AI yet", "Moved to the next week", "Not done"])


if __name__ == "__main__":
    unittest.main()

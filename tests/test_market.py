"""A2: competitors are scored from the same questions and answers, by the same rule, as the business."""
import unittest
from unittest import mock

from agents.phase5.market import build_ladder, chosen_competitors, competitor_mentioned, measure_business, target_mentioned
from tests.test_scan_run import FakeCol, ObjectId, main

PROVIDERS = ("perplexity", "chatgpt", "claude", "gemini")
QUESTIONS = [{"id": str(i), "category": "branded" if i <= 2 else "non-branded"} for i in range(1, 6)]


def answer(text="", sources=(), mentioned=False, state="ok"):
    return {"fetch_status": state, "llm_response": text, "sources": list(sources), "references": [], "idea_candidates": [],
            "mentioned": mentioned, "status": "Mentioned" if mentioned else "Not Mentioned"}


def results(per_question):
    """per_question: {qid: {provider: answer}} - a provider missing from the dict did not answer."""
    return {qid: {"id": qid, "providers": {p: a for p, a in provs.items()}} for qid, provs in per_question.items()}


class Mentions(unittest.TestCase):
    def test_named_in_answer_or_cited_counts(self):
        self.assertTrue(competitor_mentioned(answer("Try Rival Bistro for dinner."), "rival.com", "Rival Bistro"))
        self.assertTrue(competitor_mentioned(answer("Some text", sources=["www.rival.com"]), "rival.com", None))
        self.assertTrue(competitor_mentioned(answer("x", sources=["uk.rival.com"]), "rival.com", None))
        self.assertFalse(competitor_mentioned(answer("Nothing relevant here.", sources=["other.com"]), "rival.com", "Rival Bistro"))
        self.assertFalse(competitor_mentioned(answer("There is no mention of Rival Bistro."), "rival.com", "Rival Bistro"))

    def test_target_uses_the_stored_verdict(self):
        self.assertTrue(target_mentioned(answer(mentioned=True)))
        self.assertFalse(target_mentioned(answer()))


class Ladder(unittest.TestCase):
    def _data(self):
        per_q = {}
        for q in ("1", "2", "3", "4", "5"):
            per_q[q] = {p: answer("Generic answer.") for p in PROVIDERS}
        # the business is mentioned in questions 1-3 by every model (1 and 2 are branded and are not compared)
        for q in ("1", "2", "3"):
            for p in PROVIDERS:
                per_q[q][p] = answer("Me is great.", mentioned=True)
        # Rival is named in questions 1-4 by every model; Minor is cited once by one model
        for q in ("1", "2", "3", "4"):
            for p in PROVIDERS:
                per_q[q][p]["llm_response"] += " Rival Bistro is also good."
        per_q["5"]["chatgpt"]["sources"] = ["minor.com"]
        return results(per_q)

    def test_scores_and_order(self):
        comps = [{"domain": "rival.com", "name": "Rival Bistro"}, {"domain": "minor.com", "name": "Minor"}]
        out = build_ladder(self._data(), QUESTIONS, "me.com", "Me", comps)
        by = {r["domain"]: r for r in out["rows"]}
        self.assertEqual([r["domain"] for r in out["rows"]], ["rival.com", "me.com", "minor.com"])
        # only the 3 non-branded questions (3, 4, 5) are compared
        self.assertEqual(by["me.com"]["score"], 33)        # hit in q3 only -> 1 of 3
        self.assertEqual(by["rival.com"]["score"], 67)     # named in q3, q4 -> 2 of 3
        self.assertEqual((by["rival.com"]["appeared"], by["rival.com"]["answered"]), (2, 3))
        # minor: cited only by chatgpt in q5 -> 1/3 for one model, 0 for the others -> 8
        self.assertEqual(by["minor.com"]["score"], 8)
        self.assertTrue(out["measured"])
        self.assertEqual(out["position"], 50)   # beats 1 of 2 competitors

    def test_failed_models_are_left_out_not_counted_as_misses(self):
        data = self._data()
        for q in data.values():
            q["providers"]["gemini"] = answer("", state="failed")
        out = build_ladder(data, QUESTIONS, "me.com", "Me", [{"domain": "rival.com", "name": "Rival Bistro"}])
        me = next(r for r in out["rows"] if r["is_user"])
        self.assertEqual(me["score"], 33)       # same as with 4 models: failed one ignored
        self.assertEqual(measure_business(data, QUESTIONS, target_mentioned)["answered"], 5)

    def test_no_competitors_means_no_ladder(self):
        out = build_ladder(self._data(), QUESTIONS, "me.com", "Me", [])
        self.assertFalse(out["measured"])
        self.assertIsNone(out["position"])

    def test_top_of_ladder_is_100(self):
        out = build_ladder(self._data(), QUESTIONS, "me.com", "Me", [{"domain": "nobody.com", "name": "Nobody Ltd"}])
        self.assertEqual(out["position"], 100)

    def test_the_business_itself_is_never_its_own_competitor(self):
        out = build_ladder(self._data(), QUESTIONS, "me.com", "Me", [{"domain": "www.me.com", "name": "Me"}])
        self.assertEqual(len(out["rows"]), 1)
        self.assertFalse(out["measured"])


class FinalizeUsesMeasuredMarket(unittest.IsolatedAsyncioTestCase):
    async def test_market_position_flows_into_the_wonder_score(self):
        bid = ObjectId()
        biz = FakeCol([{"_id": bid, "businessName": "Me"}])
        runs, jobs = FakeCol(), FakeCol()
        with mock.patch.object(main, "businesses_col", biz), mock.patch.object(main, "scan_runs_col", runs), \
             mock.patch.object(main, "phase5_jobs_col", jobs), mock.patch.object(main, "notifications_col", None):
            rid = await main._scan_run_create(business_id=str(bid), user_id="u1", url="me.com", trigger="manual_tracker", legs=["tracker"])
            await main._scan_run_set_leg(rid, "competitors", "ok", market_position=100)
            await main._scan_run_set_leg(rid, "tracker", "ok", mention_rate=50, job_id="j1")
            run = await main._scan_run_finalize(rid)
        self.assertTrue(run["inputs"]["market_measured"])
        self.assertEqual(run["inputs"]["market_position"], 100)

    async def test_crawl_only_run_takes_market_from_the_latest_tracker_run(self):
        bid = ObjectId()
        biz = FakeCol([{"_id": bid, "businessName": "Me"}])
        runs = FakeCol()
        jobs = FakeCol([{"job_id": "j1", "business_id": str(bid), "job_type": "core", "model": "multi", "status": "completed", "created_at": "2026-10-01",
                         "results": {}, "questions": [{"id": "1"}], "market_ladder": {"measured": True, "position": 50}}])
        with mock.patch.object(main, "businesses_col", biz), mock.patch.object(main, "scan_runs_col", runs), \
             mock.patch.object(main, "phase5_jobs_col", jobs), mock.patch.object(main, "notifications_col", None), \
             mock.patch.object(main, "_latest_completed_tracker_mention", mock.AsyncMock(return_value=(40.0, None, "j1"))):
            rid = await main._scan_run_create(business_id=str(bid), user_id="u1", url="me.com", trigger="manual_analyzer", legs=["crawl"])
            await main._scan_run_set_leg(rid, "crawl", "ok", score=80)
            run = await main._scan_run_finalize(rid)
        self.assertEqual(run["inputs"]["market_position"], 50)
        self.assertTrue(run["inputs"]["market_measured"])


class ChosenCompetitors(unittest.TestCase):
    """The ranking is against the competitors the owner picked, not whoever the run discovered."""

    KNOWN = [{"domain": "quicklyservices.com", "name": "LocoShop"}, {"domain": "banikh.com", "name": "banikh.com"},
             {"domain": "found.com", "name": "Found By The Run"}]

    def test_picks_keep_their_real_name_and_nothing_else_is_added(self):
        out = chosen_competitors(["quicklyservices.com", "https://www.banikh.com/", "Corner Shop", "banikh.com"], self.KNOWN)
        self.assertEqual([(c["domain"], c["name"]) for c in out],
                         [("quicklyservices.com", "LocoShop"), ("banikh.com", "banikh.com"), ("", "Corner Shop")])

    def test_no_picks_means_empty_so_discovery_is_used(self):
        self.assertEqual(chosen_competitors([], self.KNOWN), [])
        self.assertEqual(chosen_competitors(None, None), [])

    def test_at_most_five(self):
        self.assertEqual(len(chosen_competitors([f"c{i}.com" for i in range(9)], [])), 5)

    def test_ladder_counts_a_pick_nobody_mentioned_and_a_name_only_pick(self):
        data = results({q: {p: answer("Try LocoShop or Corner Shop.") for p in PROVIDERS} for q in ("3", "4", "5")})
        picks = chosen_competitors(["quicklyservices.com", "silent.com", "Corner Shop"], self.KNOWN)
        rows = {r["name"]: r for r in build_ladder(data, QUESTIONS, "me.com", "Me", picks)["rows"]}
        self.assertEqual(rows["LocoShop"]["appeared"], 3)        # named by its name, not its address
        self.assertEqual(rows["Corner Shop"]["appeared"], 3)
        self.assertEqual((rows["silent.com"]["score"], rows["silent.com"]["appeared"]), (0, 0))
        self.assertEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()

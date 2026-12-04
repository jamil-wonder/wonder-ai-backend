"""This week's plan follows the brief: only complete, evidence-based jobs."""
import json
import unittest
from unittest import mock

from agents.plan import build, drafts, engine

AIS = ["perplexity", "chatgpt", "claude", "gemini"]


def result(missed=(), refs=(), text=""):
    return {"providers": {ai: {
        "fetch_status": "ok", "mentioned": ai not in missed,
        "references": list(refs) if ai in missed else [], "llm_response": text if ai in missed else "",
    } for ai in AIS}}


def check(rows):
    """rows: {id: (question, result)}"""
    return {"questions": [{"id": k, "text": v[0]} for k, v in rows.items()], "results": {k: v[1] for k, v in rows.items()}}


JOB = check({
    "q1": ("What do reviews say about Ember?", result(missed=["claude"])),
    "q6": ("Where can I get bottomless brunch in Soho?", result(missed=AIS, refs=["timeout.com", "rival.com"], text="Try Flat Iron.")),
    "q7": ("Best steakhouse in Soho for groups?", result(missed=["claude"], refs=["timeout.com", "squaremeal.co.uk"])),
    "q8": ("Steak and tacos in Soho?", result()),
})
TYPES = {"1": "branded", "6": "non-branded", "7": "local-seo", "8": "broad-seo"}
BUSINESS = {
    "businessName": "Ember", "url": "https://ember.example/", "category": "Restaurant & Food", "location": "Soho, London, UK",
    "services": ["Bottomless brunch", "Group dining"], "trackedQuestions": [{"id": int(k), "type": v} for k, v in TYPES.items()],
    "systemCompetitors": [{"domain": "rival.com", "name": "Flat Iron"}],
    "latest_scrape_result": {
        "fetch": {"ok": True}, "scores": {"schema": {"hasLocalBusinessType": False}}, "phones": ["+442000000000"],
        "locations": [{"city": "London", "area": "Soho", "country": "UK", "postalCode": "W1F 0DF", "address": "Soho · 1 Test Street, W1F 0DF"}],
        "hasMobileMeta": True, "sitemapFound": True,
    },
}
PAGE = "Ember steakhouse in Soho. " + "We cook steak over fire. " * 40 + "Bottomless brunch on Saturdays."


def job(kind, key="a", minutes=15, targets=(), done=None):
    return {"id": f"{kind}:{key}", "type": kind, "instruction": "Do it", "why": "Because", "minutes": minutes,
            "steps": ["one", "two"], "targets": list(targets), "draft": {"body": "text"}, "done_at": done}


class Gaps(unittest.TestCase):
    def test_lost_first_named_questions_skipped_branded_ignored(self):
        gaps = engine.find_gaps(JOB, TYPES, ["Flat Iron"])
        self.assertEqual([g["id"] for g in gaps], ["q6", "q7"])
        self.assertTrue(gaps[0]["lost"])
        self.assertEqual(gaps[0]["rivals"], ["Flat Iron"])
        self.assertEqual(engine.count_lost(JOB), 1)

    def test_could_win_is_only_said_about_lost_questions(self):
        gaps = engine.find_gaps(JOB, TYPES, [])
        self.assertEqual(engine.impact_line(engine.targets_of(gaps[:1]), 1), "Could win you 1 of the 1 question you're missing.")
        self.assertEqual(engine.impact_line(engine.targets_of(gaps[1:]), 1), "Goes after 1 question where Claude didn't name you.")
        self.assertEqual(engine.impact_line([], 1), "")


class WebsiteFixes(unittest.TestCase):
    def fixes(self, business=BUSINESS, live=None):
        live = live or {"bot_access": {"gptbot": True}, "page_text": PAGE, "sitemap_found": True}
        return engine.website_fixes(business, business["latest_scrape_result"], live, [])

    def test_missing_markup_and_unsaid_service_become_jobs(self):
        self.assertEqual([j["id"] for j in self.fixes()], ["website:local-schema", "website:say-group-dining"])

    def test_code_uses_only_what_the_site_says(self):
        code = self.fixes()[0]["draft"]["body"]
        data = json.loads(code.split(">", 1)[1].rsplit("<", 1)[0])
        self.assertEqual(data["address"]["streetAddress"], "1 Test Street")
        self.assertEqual(data["telephone"], "+442000000000")
        self.assertIn("[OPENING HOURS", data["openingHours"])

    def test_online_business_is_not_told_to_add_local_markup(self):
        online = {**BUSINESS, "location": "Online / everywhere"}
        self.assertNotIn("website:local-schema", [j["id"] for j in self.fixes(online)])

    def test_blocked_only_when_the_live_file_blocks(self):
        ids = [j["id"] for j in self.fixes(live={"bot_access": {"claudebot": False}, "page_text": None})]
        self.assertEqual(ids[0], "website:robots")
        self.assertNotIn("website:robots", [j["id"] for j in self.fixes(live={"bot_access": None, "page_text": None})])

    def test_a_page_in_another_script_is_not_judged_on_english_wording(self):
        bangla = "আপনার অনলাইন স্টোর তৈরি করুন " * 60
        ids = [j["id"] for j in self.fixes(live={"bot_access": None, "page_text": bangla})]
        self.assertEqual(ids, ["website:local-schema"])

    def test_filler_words_and_hyphens_do_not_make_a_service_missing(self):
        self.assertTrue(engine.mentions("We take COD and sell e-commerce themes", "COD support"))
        self.assertTrue(engine.mentions("e-commerce store themes", "ecommerce store themes"))

    def test_half_of_a_two_part_service_on_the_page_is_enough(self):
        both = {**BUSINESS, "services": ["Tacos and small plates", "Group dining"]}
        ids = [j["id"] for j in self.fixes(both, live={"bot_access": None, "page_text": PAGE + " Meat. Fire. Tacos."})]
        self.assertNotIn("website:say-tacos-and-small-plates", ids)

    def test_unread_page_gives_no_wording_job(self):
        ids = [j["id"] for j in self.fixes(live={"bot_access": None, "page_text": "Loading..."})]
        self.assertEqual(ids, ["website:local-schema"])


class Drafts(unittest.TestCase):
    FACTS = [{"id": "F1", "text": "Offers: 90 minute bottomless brunch.", "source": "profile"}]

    def test_made_up_figures_become_gaps_and_claims_are_cut(self):
        out = drafts.guard("Brunch is 90 minutes for £45 from 12pm. We are award-winning. Book today.", self.FACTS)
        self.assertEqual(out, "Brunch is 90 minutes for [PRICE] from [TIME]. Book today.")
        self.assertEqual(engine.placeholders(out), ["PRICE", "TIME"])


class DraftFacts(unittest.TestCase):
    def test_labels_and_ambiguous_phone_are_not_offered_to_drafts(self):
        two = {**BUSINESS, "targetAudience": "steak lovers", "extraLocations": ["City of London, London, UK"]}
        two["latest_scrape_result"] = {**BUSINESS["latest_scrape_result"], "phones": ["+442000000000"]}
        text = " ".join(f["text"] for f in drafts.draft_facts(two))
        self.assertNotIn("Type of business", text)
        self.assertNotIn("steak lovers", text)
        self.assertNotIn("+442000000000", text)
        self.assertIn("Also at: City of London", text)


class Assembling(unittest.TestCase):
    def test_website_first_one_of_each_under_an_hour(self):
        jobs = engine.assemble([], [job("website", "a", 20), job("website", "b", 15)], [job("content", "c", 25)], [job("bonus", "d", 10)], set())
        self.assertEqual([j["type"] for j in jobs], ["website", "content", "bonus"])
        self.assertLessEqual(sum(j["minutes"] for j in jobs), 60)

    def test_ticked_jobs_never_come_back_and_incomplete_ones_are_hidden(self):
        broken = {**job("content", "x"), "draft": None}
        jobs = engine.assemble([], [job("website", "a")], [broken], [job("bonus", "d")], {"website:a"})
        self.assertEqual([j["id"] for j in jobs], ["bonus:d"])

    def test_unfinished_jobs_carry_over_unless_the_site_no_longer_needs_them(self):
        previous = [job("website", "fixed"), job("website", "still"), job("content", "c"), job("bonus", "d", done="2026-11-30")]
        kept = engine.carried_over(previous, [job("website", "still")])
        self.assertEqual([j["id"] for j in kept], ["website:still", "content:c"])


class Titles(unittest.TestCase):
    def test_names_get_their_capitals_and_the_wording_always_reads(self):
        sources = ["Which platforms help Bangladeshi shops?", "Is there an ecommerce platform for a Bangladeshi seller?"]
        self.assertEqual(engine.proper_case("bangladeshi ecommerce platform", sources), "Bangladeshi ecommerce platform")
        old = {"type": "content", "instruction": "Add a page about bangladeshi ecommerce platform", "targets": [{"text": sources[0]}]}
        self.assertEqual(engine.retitled(old, [])["instruction"], "Add a “Bangladeshi ecommerce platform” page to your website")
        self.assertEqual(engine.retitled({"type": "bonus", "instruction": "Check your listing"}, [])["instruction"], "Check your listing")


class Subjects(unittest.TestCase):
    def test_the_same_page_twice_is_spotted(self):
        self.assertTrue(engine.same_subject("Add a page about ecommerce store themes and payments", "Add a page about ecommerce themes and payments"))
        self.assertFalse(engine.same_subject("Add a page about group dining", "Add a page about Sunday roast"))


class Building(unittest.IsolatedAsyncioTestCase):
    async def test_a_week_of_three_complete_jobs(self):
        async def ask(prompt, timeout_sec=None):
            if "plan ONE new page" in prompt:
                return {"question_ids": ["q6", "made-up"], "topic": "a bottomless brunch", "title": "Brunch", "body": "Join us for brunch. " * 20}
            return {"title": "Hello", "body": "We would love to be considered for your guides. " * 5 + "[YOUR NAME]"}

        site = {"bot_access": None, "page_text": PAGE, "sitemap_found": True}
        out = await build.build_jobs(BUSINESS, JOB, [], set(), set(), ask, site=site)
        self.assertEqual([j["type"] for j in out["jobs"]], ["website", "content", "bonus"])
        content = out["jobs"][1]
        self.assertEqual(content["instruction"], "Add a “Bottomless brunch” page to your website")
        self.assertEqual([t["id"] for t in content["targets"]], ["q6"])
        self.assertIn("Flat Iron was named instead", content["why"])
        self.assertEqual(out["jobs"][2]["instruction"], "Ask Time Out to include Ember")
        self.assertIn("YOUR NAME", out["jobs"][2]["draft"]["fill_in"])

    async def test_no_draft_means_no_job(self):
        ask = mock.AsyncMock(side_effect=RuntimeError("down"))
        site = {"bot_access": None, "page_text": None, "sitemap_found": True}
        out = await build.build_jobs(BUSINESS, JOB, [], set(), set(), ask, site=site)
        self.assertEqual([j["id"] for j in out["jobs"]], ["website:local-schema"])


if __name__ == "__main__":
    unittest.main()

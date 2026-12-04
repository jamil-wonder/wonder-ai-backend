"""L2: questions follow the kind of business - not one venue template."""
import re
import unittest
from unittest import mock

from agents.phase5 import questions as q
from agents.phase5.question_profile import family_for, question_profile, uses_location, violates_profile

HOSP = re.compile(r"\b(book|booking|reserve|reservation|table|stay|visit|menu)\b", re.I)


class Profiles(unittest.TestCase):
    def test_every_onboarding_category_has_a_family(self):
        from scraping.category import CATEGORIES
        for c in CATEGORIES:
            self.assertNotEqual(family_for(c), "general", c)

    def test_free_text_categories(self):
        self.assertEqual(family_for("E-Commerce SaaS"), "software")
        self.assertEqual(family_for("Restaurant", "Indian"), "hospitality")
        self.assertEqual(family_for("Plumber"), "local_service")
        self.assertEqual(family_for("Something odd"), "general")

    def test_location_rules(self):
        self.assertTrue(uses_location(question_profile("Restaurant & Food"), ""))      # required
        self.assertFalse(uses_location(question_profile("Technology & Software"), "Manchester"))  # never
        self.assertTrue(uses_location(question_profile("Retail & Shopping"), "Leeds"))   # optional, has one
        self.assertFalse(uses_location(question_profile("Retail & Shopping"), ""))       # optional, none

    def test_venue_words_only_allowed_in_hospitality(self):
        text = "Where can I book a table at a good place?"
        self.assertFalse(violates_profile(text, question_profile("Restaurant & Food")))
        for cat in ("Technology & Software", "Legal Services", "Retail & Shopping", "Healthcare & Medical", "Beauty & Personal Care"):
            self.assertTrue(violates_profile(text, question_profile(cat)), cat)
        self.assertTrue(violates_profile("Can I visit the clinic?", question_profile("Healthcare & Medical")))
        self.assertFalse(violates_profile("Which dentist offers appointments on Saturday?", question_profile("Healthcare & Medical")))


class Generation(unittest.IsolatedAsyncioTestCase):
    async def _generate(self, ctx, candidates):
        prompts = []

        async def fake_pplx(prompt, retry_once=True, timeout_sec=None):
            prompts.append(prompt)
            return candidates

        with mock.patch.object(q, "_fetch_page_context", mock.AsyncMock(return_value={})), \
             mock.patch.object(q, "_call_perplexity_with_retry", fake_pplx), \
             mock.patch.object(q, "_call_openai_chat_json", mock.AsyncMock(return_value=None)):
            out = await q.generate_brand_questions("https://acme.com", business_context=ctx, return_groups=True)
        return out, prompts

    async def test_software_prompt_has_no_venue_wording_and_no_place(self):
        ctx = {"name": "Acme", "category": "Technology & Software", "sub_type": "Invoicing", "location": "",
               "services": ["Invoicing", "Payroll"], "target_audience": "freelancers"}
        cands = {
            "branded_queries": [f"What do reviews say about Acme invoicing software {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
            "non_branded_queries": [f"Which invoicing software suits freelancers option {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
            "local_seo_queries": [f"Which payroll software is best for small teams use case {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
            "broad_seo_queries": [f"What are the best alternatives for invoicing tools variant {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
        }
        out, prompts = await self._generate(ctx, cands)
        self.assertEqual(len(out["questions"]), 20)
        prompt = prompts[0]
        self.assertIn("NOT a hospitality", prompt)
        self.assertIn("freelancers", prompt)           # the audience is used
        self.assertIn("do not put a place name", prompt.lower().replace("do not put a place name", "do not put a place name"))
        self.assertNotIn("Primary location to use in every local query", prompt)
        self.assertNotIn("Where can I book", prompt)

    async def test_venue_wording_is_dropped_for_non_venues(self):
        ctx = {"name": "Acme", "category": "Technology & Software", "location": "", "services": ["Invoicing"]}
        cands = {
            "branded_queries": [f"Can I book a demo of Acme invoicing {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(4)] + [f"Is Acme invoicing worth it {i} with v{i}one v{i}two v{i}three?" for i in range(4)],
            "non_branded_queries": [f"Which invoicing software is cheapest plan {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
            "local_seo_queries": [f"Which invoicing software has the best support tier {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
            "broad_seo_queries": [f"Which invoicing software integrates with banks option {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
        }
        out, _ = await self._generate(ctx, cands)
        for text in out["questions"]:
            self.assertIsNone(HOSP.search(text), text)

    async def test_restaurant_still_requires_and_uses_location(self):
        with self.assertRaises(ValueError):
            await self._generate({"name": "Cornus", "category": "Restaurant & Food", "location": ""}, {})
        ctx = {"name": "Cornus", "category": "Restaurant & Food", "location": "Belgravia", "services": ["French dining"]}
        cands = {
            "branded_queries": [f"Can I book a table at Cornus for dining {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
            "non_branded_queries": [f"Which French dining restaurant in Belgravia is best for an anniversary {o} with w{o}alpha w{o}beta w{o}gamma?" for o in
                                    ("dinner", "lunch", "weekend", "celebration", "surprise", "evening", "party", "treat")],
            "local_seo_queries": [f"Where is the best French dining restaurant in Belgravia for a {o} with w{o}alpha w{o}beta w{o}gamma?" for o in
                                  ("date night", "birthday", "business lunch", "family meal", "quiet dinner", "group", "proposal", "Sunday lunch")],
            "broad_seo_queries": [f"Which French dining restaurant near Mayfair would people recommend {i} with w{i}alpha w{i}beta w{i}gamma?" for i in range(8)],
        }
        out, prompts = await self._generate(ctx, cands)
        self.assertEqual(len(out["questions"]), 20)
        self.assertIn('Every question MUST include the same business location: "Belgravia"', prompts[0])
        self.assertNotIn("NOT a hospitality", prompts[0])
        self.assertTrue(any("book a table" in t.lower() for t in out["questions"]))  # allowed for a restaurant


if __name__ == "__main__":
    unittest.main()

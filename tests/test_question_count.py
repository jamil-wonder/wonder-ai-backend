"""Phase 1 fix 1 (brief, 29 Nov 2026): question writing always returns exactly 20.

Before, each attempt was judged on its own; a group that came up one short on every attempt
stayed short and the customer got 19 questions and was asked to write one themselves."""
import unittest
from unittest import mock

from agents.phase5 import questions as q

CTX = {"name": "Acme", "category": "Technology & Software", "sub_type": "Invoicing", "location": "",
       "services": ["Invoicing", "Payroll"], "target_audience": "freelancers"}


def _batch(tag: str, branded: int, non_branded: int, local: int, broad: int) -> dict:
    """A fake AI reply: `n` valid, distinct questions per group (tag keeps attempts distinct)."""
    return {
        "branded_queries": [f"What do reviews say about Acme invoicing software {tag}{i} with {tag}{i}alpha {tag}{i}beta {tag}{i}gamma?" for i in range(branded)],
        "non_branded_queries": [f"Which invoicing software suits freelancers option {tag}{i} with {tag}{i}alpha {tag}{i}beta {tag}{i}gamma?" for i in range(non_branded)],
        "local_seo_queries": [f"Which payroll software is best for small teams use case {tag}{i} with {tag}{i}alpha {tag}{i}beta {tag}{i}gamma?" for i in range(local)],
        "broad_seo_queries": [f"What are the best alternatives for invoicing tools variant {tag}{i} with {tag}{i}alpha {tag}{i}beta {tag}{i}gamma?" for i in range(broad)],
    }


class ExactlyTwenty(unittest.IsolatedAsyncioTestCase):
    async def _run(self, replies: list, openai_reply=None):
        prompts: list[str] = []
        queue = list(replies)

        async def fake_pplx(prompt, retry_once=True, timeout_sec=None):
            prompts.append(prompt)
            return queue.pop(0) if queue else None

        with mock.patch.object(q, "_fetch_page_context", mock.AsyncMock(return_value={})), \
             mock.patch.object(q, "_call_perplexity_with_retry", fake_pplx), \
             mock.patch.object(q, "_call_openai_chat_json", mock.AsyncMock(return_value=openai_reply)), \
             mock.patch.object(q.asyncio, "sleep", mock.AsyncMock()):
            out = await q.generate_brand_questions("https://acme.com", business_context=CTX, return_groups=True)
        return out, prompts

    async def test_short_groups_are_topped_up_from_later_attempts(self):
        # attempt 1: one short in broad; attempt 2: the missing broad one (and other groups' repeats)
        out, prompts = await self._run([_batch("a", 5, 5, 5, 4), _batch("b", 0, 0, 0, 3)])
        self.assertEqual(len(out["questions"]), 20)
        self.assertEqual([len(out["questionGroups"][g]) for g in ("branded", "nonBranded", "localSeo", "broadSeo")], [5, 5, 5, 5])
        self.assertEqual(len(prompts), 2)                    # stopped as soon as it was complete
        self.assertIn("Still needed: 1 more broad SEO", prompts[1])
        self.assertIn("Already accepted", prompts[1])

    async def test_never_returns_19_when_one_group_is_always_short(self):
        # every attempt gives only 4 broad questions and they repeat - the old code returned 19
        same = _batch("x", 6, 6, 6, 4)
        out, _ = await self._run([same] * 3)
        self.assertEqual(len(out["questions"]), 20)
        self.assertEqual(len(set(out["questions"])), 20)    # no duplicates
        self.assertEqual(len(out["questionGroups"]["broadSeo"]), 4)   # its real group is kept...
        self.assertEqual(sum(len(v) for v in out["questionGroups"].values()), 20)  # ...a spare from another group fills the gap

    async def test_too_few_usable_questions_is_an_error_not_a_short_list(self):
        with self.assertRaises(ValueError) as err:
            await self._run([_batch("y", 3, 3, 3, 3)] * 3)
        self.assertIn("try again", str(err.exception).lower())

    async def test_first_attempt_complete_makes_one_call(self):
        out, prompts = await self._run([_batch("z", 8, 8, 8, 8)])
        self.assertEqual(len(out["questions"]), 20)
        self.assertEqual(len(prompts), 1)


if __name__ == "__main__":
    unittest.main()

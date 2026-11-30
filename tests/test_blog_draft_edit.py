"""F8: saving edits to a draft and marking it published - only for the owner's own drafts."""
import unittest
from unittest import mock

from fastapi import HTTPException

from models.blog_models import BlogDraftEditSection
from tests.test_scan_run import FakeCol, ObjectId, main


class Weekly(FakeCol):
    async def update_one(self, q, upd, **kw):
        d = await self.find_one(q)
        if d:
            d.update(upd.get("$set") or {})


class DraftEdit(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        text = "Cornus serves seasonal French food in Belgravia. " * 3
        self.col = Weekly([{
            "_id": ObjectId(), "business_id": "b1", "user_id": "u1", "week_id": "2026-W42",
            "drafts": [{"id": "d1", "sections": [{"id": "s1", "heading": "Intro", "content": text}, {"id": "s2", "heading": "Menu", "content": "Short."}]},
                       {"id": "d2", "sections": []}],
        }])
        p = mock.patch.object(main, "weekly_blog_suggestions_col", self.col)
        p.start()
        self.addCleanup(p.stop)

    def req(self, **kw):
        return main.BlogDraftUpdateRequest(business_id="b1", draft_id="d1", **kw)

    async def test_edit_saves_text_and_recomputes_words(self):
        out = await main.api_blogs_weekly_draft_update(self.req(sections=[BlogDraftEditSection(id="s2", content="  A new, longer menu section with nine words in it.  ")]), {"id": "u1"})
        sec = {s["id"]: s for s in self.col.docs[0]["drafts"][0]["sections"]}
        self.assertEqual(sec["s2"]["content"], "A new, longer menu section with nine words in it.")
        self.assertTrue(sec["s1"]["content"].startswith("Cornus serves"))        # untouched section stays
        self.assertEqual(out["draft"]["wordCount"], sum(len(s["content"].split()) for s in sec.values()))
        self.assertIn("edited_at", out["draft"])

    async def test_mark_published_and_unpublished(self):
        out = await main.api_blogs_weekly_draft_update(self.req(published=True), {"id": "u1"})
        self.assertTrue(out["draft"]["published_at"])
        out = await main.api_blogs_weekly_draft_update(self.req(published=False), {"id": "u1"})
        self.assertIsNone(out["draft"]["published_at"])
        self.assertNotIn("published_at", self.col.docs[0]["drafts"][1])           # the other draft is untouched

    async def test_someone_elses_draft_is_not_found(self):
        with self.assertRaises(HTTPException) as cm:
            await main.api_blogs_weekly_draft_update(self.req(published=True), {"id": "intruder"})
        self.assertEqual(cm.exception.status_code, 404)

    async def test_unknown_draft_is_not_found(self):
        with self.assertRaises(HTTPException) as cm:
            await main.api_blogs_weekly_draft_update(main.BlogDraftUpdateRequest(business_id="b1", draft_id="nope", published=True), {"id": "u1"})
        self.assertEqual(cm.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()

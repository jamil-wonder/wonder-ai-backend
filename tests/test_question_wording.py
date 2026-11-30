import unittest

from agents.phase5.questions import invented_claim, verbatim_category_label


class WordingTests(unittest.TestCase):
    def test_filing_label_is_not_pasted_into_a_question(self):
        self.assertTrue(verbatim_category_label("Top-rated professional services for bars?", "Professional Services", []))
        self.assertTrue(verbatim_category_label("Best restaurant & food near me?", "Restaurant & Food", []))

    def test_plain_single_word_category_is_fine(self):
        self.assertFalse(verbatim_category_label("Best restaurant in Soho?", "Restaurant", []))

    def test_phrase_the_business_uses_itself_is_fine(self):
        self.assertFalse(verbatim_category_label("Who offers professional services for bars?", "Professional Services", ["professional services"]))

    def test_invented_claims_are_caught_unless_the_profile_says_so(self):
        self.assertEqual(invented_claim("Best Michelin-starred restaurant in Soho?", "A neighbourhood bistro"), "michelin")
        self.assertIsNone(invented_claim("Best Michelin-starred restaurant in Soho?", "Our Michelin-starred tasting menu"))
        self.assertIsNone(invented_claim("Best bistro in Soho?", "A neighbourhood bistro"))


if __name__ == "__main__":
    unittest.main()


class SuggestExtraTests(unittest.IsolatedAsyncioTestCase):
    async def test_keeps_only_valid_new_questions(self):
        from unittest import mock

        from agents.phase5 import questions

        fake = {"questions": [
            {"type": "branded", "text": "Is Cafe Rio good for brunch?"},
            {"type": "nonBranded", "text": "Where can I get a good brunch in Leeds?"},
            {"type": "nonBranded", "text": "Is Cafe Rio the best brunch place?"},               # names the brand
            {"type": "nonBranded", "text": "Best Michelin-starred brunch in Leeds?"},          # invented claim
            {"type": "localSeo", "text": "Best cafe in Leeds?"},                                # repeat
        ]}
        ctx = {"name": "Cafe Rio", "category": "Cafe", "location": "Leeds", "description": "A friendly brunch cafe", "services": ["brunch"]}
        with mock.patch.object(questions, "_call_openai_chat_json", mock.AsyncMock(return_value=fake)):
            out = await questions.suggest_extra_questions(ctx, ["Best cafe in Leeds?"], count=6)
        self.assertEqual([q["text"] for q in out], ["Is Cafe Rio good for brunch?", "Where can I get a good brunch in Leeds?"])

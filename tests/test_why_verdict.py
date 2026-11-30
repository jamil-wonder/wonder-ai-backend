"""B5: the 'Why' is written from the verdict, so it can never contradict it."""
import unittest

from agents.phase5.helpers import _why_for_verdict as why


def w(**kw):
    base = dict(status="Mentioned", domain="cornus.co.uk", named_in_answer=False, named_evidence=None, cited_as_source=False,
                position=None, source_count=0, reference_count=0, model_reasoning="")
    base.update(kw)
    return why(**base)


class Why(unittest.TestCase):
    def test_named_quotes_the_sentence(self):
        out = w(named_in_answer=True, named_evidence="For fine dining, Cornus is a strong choice.", position=2)
        self.assertIn("Named in the answer (rank #2)", out)
        self.assertIn("Cornus is a strong choice", out)

    def test_cited_only_says_so(self):
        out = w(cited_as_source=True)
        self.assertIn("does not name the business", out)
        self.assertIn("cites cornus.co.uk", out)

    def test_named_and_cited(self):
        self.assertIn("also cites", w(named_in_answer=True, named_evidence="Cornus is great.", cited_as_source=True))

    def test_a_model_saying_not_mentioned_cannot_sit_under_a_mentioned_row(self):
        out = w(named_in_answer=True, named_evidence="Cornus is great.", model_reasoning="The site is not mentioned anywhere.")
        self.assertNotIn("not mentioned", out.lower())

    def test_a_miss_is_a_miss(self):
        out = w(status="Not Mentioned", source_count=3, reference_count=1, model_reasoning="Cornus is mentioned as the top choice.")
        self.assertIn("neither names the business nor cites", out)
        self.assertIn("4 other sources", out)
        self.assertNotIn("top choice", out)       # a reasoning that argues for a mention is dropped

    def test_a_miss_keeps_a_model_reason_that_agrees(self):
        out = w(status="Not Mentioned", model_reasoning="The site is not mentioned; only chain restaurants are listed.")
        self.assertIn("only chain restaurants", out)


if __name__ == "__main__":
    unittest.main()

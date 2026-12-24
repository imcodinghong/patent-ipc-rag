"""Boundary tests for the public synthetic example and its strict ID policy."""

import json
import unittest
from dataclasses import replace

from examples.retrieval_demo import (
    DEFAULT, Case, Weights, build_prompt, cosine, filing_pattern, retrieval_score, retrieve, validate_response,
)


VARIANTS = {
    "cosine": Weights(1, 0, 0, 0, 0),
    "full": DEFAULT,
    "no_ipc": replace(DEFAULT, ipc_subclass=0, ipc_section=0),
    "no_filings": replace(DEFAULT, filings=0),
    "no_keywords": replace(DEFAULT, keywords=0),
}

QUERY = Case("q", 2022, "A01B", (1, 0), (1, 2, 3), frozenset({"sensor"}))
PAST = replace(QUERY, case_id="past", year=2021, label=1)
FLAT = replace(PAST, case_id="flat", label=0, embedding=(0, 1))


class RetrievalTests(unittest.TestCase):
    def test_year_boundary_and_candidate_identity(self):
        cases = [
            replace(PAST, year=2023, case_id="future"),
            replace(PAST, year=2022, case_id="same-year"),
            replace(PAST, case_id="q"),
            replace(PAST, case_id="missing", label=None),
            PAST,
        ]
        self.assertEqual([c.case_id for c, _ in retrieve(QUERY, cases, 5)], ["past"])

    def test_quota_and_deterministic_tie_break(self):
        tied = replace(PAST, case_id="zzz")
        for cases in ([PAST, tied, FLAT], [tied, FLAT, PAST]):
            self.assertEqual([case for case, _ in retrieve(QUERY, cases)], [PAST, FLAT])

    def test_bad_quota_and_empty_pool(self):
        with self.assertRaises(ValueError):
            retrieve(QUERY, [], 0)
        self.assertEqual(retrieve(QUERY, []), [])

    def test_pattern_ignores_scale_and_uses_trailing_window(self):
        self.assertEqual(filing_pattern([1, 2, 3]), filing_pattern([10, 20, 30]))
        self.assertEqual(filing_pattern([100, 0, 0, 0, 0, 0]), (0,) * 5)

    def test_embedding_shape_and_zero_norm(self):
        self.assertEqual(cosine((0, 0), (1, 0)), 0)
        with self.assertRaises(ValueError):
            cosine((1,), (1, 2))

    def test_remove_each_signal_without_reweighting(self):
        expected = {"cosine": 1, "full": 1.08, "no_ipc": 0.96,
                    "no_filings": 0.92, "no_keywords": 1.0}
        for variant, score in expected.items():
            with self.subTest(variant=variant):
                self.assertAlmostEqual(retrieval_score(QUERY, PAST, VARIANTS[variant]), score)

    def test_ipc_can_reverse_cosine_order(self):
        close = replace(PAST, ipc="C09D")
        same_ipc = replace(PAST, case_id="same-ipc", embedding=(0.9, 0.4))
        pool = [close, same_ipc]
        self.assertEqual(retrieve(QUERY, pool)[0][0], same_ipc)
        self.assertEqual(retrieve(QUERY, pool, weights=VARIANTS["no_ipc"])[0][0], close)

    def test_prompt_omits_query_label(self):
        labeled = replace(QUERY, label=1)
        prompt = build_prompt(labeled, retrieve(labeled, [PAST]))
        data = json.loads(prompt.split("\n", 1)[1])
        self.assertNotIn("label", data["candidate"])
        self.assertEqual(data["retrieved_cases"][0]["label"], "emergent")


class CitationTests(unittest.TestCase):
    ranked = retrieve(QUERY, [PAST, FLAT])

    def check_ids(self, ids):
        raw = json.dumps({"prediction": "emergent", "reasoning_summary": "Example",
                          "evidence_cases": ids})
        return validate_response(raw, self.ranked)

    def test_retrieved_ids(self):
        self.assertEqual(self.check_ids(["past", "flat"])["evidence_cases"], ["past", "flat"])

    def test_mixed_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "not retrieved"):
            self.check_ids(["past", "future"])

    def test_unknown_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not retrieved"):
            self.check_ids(["future"])

    def test_empty_or_malformed_evidence(self):
        for invalid in [[], None, "past", [123]]:
            with self.subTest(ids=invalid), self.assertRaises(ValueError):
                self.check_ids(invalid)

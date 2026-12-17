import unittest
from contextlib import chdir
from tempfile import TemporaryDirectory

import numpy as np
import torch

from challenge import read_jsonl, write_jsonl
from hybrid_index import lexical_weights
from hybrid_search import ROOT, fuse, maxsim, pack, predictions, ranks, score


class RetrievalTest(unittest.TestCase):
    def test_sparse_max_over_repeats_and_no_special_tokens(self):
        weights = lexical_weights([0, 7, 9, 7, 7, 2], [4, 0.1, 0, 0.8, 0.2, 1], {0, 2})
        self.assertEqual(weights, {7: 0.8})

    def test_maxsim_excludes_padding_and_other_pages(self):
        query = torch.eye(2)
        pages = [torch.tensor([[-1.0, -2.0]]), torch.tensor([[2.0, 1.0], [1.0, 3.0]])]
        lengths = torch.tensor([len(p) for p in pages])
        result = maxsim(query, torch.cat(pages), lengths)
        torch.testing.assert_close(result, torch.tensor([-3.0, 5.0]))

    def test_text_and_visual_scores(self):
        query = {
            "vectors": torch.eye(2),
            "dense": torch.tensor([1.0, 0.0]),
            "sparse": {5: 0.5},
        }
        pages = [
            dict(query, page_id=0),
            {
                "vectors": torch.tensor([[0.0, 1.0]]),
                "dense": torch.tensor([0.0, 1.0]),
                "sparse": {3: 1.0},
                "page_id": 1,
            },
        ]
        index = pack(pages, "cpu")
        self.assertEqual(
            score(query, index),
            {"dense": [1.0, 0.0], "sparse": [0.25, 0.0], "colbert": [1.0, 0.5]},
        )
        self.assertEqual(
            score({"vectors": query["vectors"]}, index), {"visual": [2.0, 1.0]}
        )

    def test_rrf_average_ranks_and_tiebreak(self):
        np.testing.assert_equal(ranks([0.0, 0.1, 0.0, 0.9]), [3.5, 2.0, 3.5, 1.0])
        pages = [5, 4, 3, 2, 1, 0]
        scores = {"dense": [1, 0, 0, 0, 0, 0], "visual": [0, 1, 0, 0, 0, 0]}
        self.assertEqual(fuse(pages, scores, [1, 0, 0, 2]), [4, 5, 0, 1, 2])
        self.assertEqual(fuse(pages, scores, [1, 0, 0, 0]), [5, 0, 1, 2, 3])
        self.assertEqual(fuse([2, 0], {"dense": [1, 1]}, [1, 0, 0, 0]), [0, 2])

    def test_reject_invalid_scores_and_weights(self):
        with self.assertRaises(ValueError):
            ranks([0, float("nan")])
        with self.assertRaises(ValueError):
            fuse([0], {}, [0, 0, 0, 0])

    def test_cached_fusion_uses_question_id_and_checks_document(self):
        with TemporaryDirectory() as work, chdir(work):
            questions = [{"question_id": q, "doc_id": "d"} for q in ["x", "y"]]
            write_jsonl("data/dev.jsonl", questions)
            write_jsonl(
                "data/pages.jsonl", [{"doc_id": "d", "page_id": i} for i in [0, 1]]
            )
            text = [
                dict(q, pages=[0, 1], ms=1, scores={"dense": [1, 0]}) for q in questions
            ]
            visual = [
                dict(q, pages=[0, 1], ms=1, scores={"visual": s})
                for q, s in zip(questions, [[1, 0], [0, 1]], strict=True)
            ]
            write_jsonl(ROOT / "text/dev.scores.jsonl", text)
            write_jsonl(ROOT / "visual/dev.scores.jsonl", reversed(visual))
            predictions("dev", [1, 0, 0, 3], 10, "out.jsonl")
            self.assertEqual(
                [r["page_ids"] for r in read_jsonl("out.jsonl")], [[0, 1], [1, 0]]
            )
            visual[0]["doc_id"] = "wrong"
            write_jsonl(ROOT / "visual/dev.scores.jsonl", visual)
            with self.assertRaisesRegex(ValueError, "Stale scores"):
                predictions("dev", [1, 0, 0, 3], 10, "out.jsonl")

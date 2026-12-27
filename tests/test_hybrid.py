import unittest

import numpy as np
import torch

from mmrag.hybrid_index import lexical_weights
from mmrag.hybrid_search import maxsim, pack, ranks, score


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

    def test_average_ranks_and_invalid_scores(self):
        np.testing.assert_equal(ranks([0.0, 0.1, 0.0, 0.9]), [3.5, 2.0, 3.5, 1.0])
        with self.assertRaises(ValueError):
            ranks([0.0, float("nan")])

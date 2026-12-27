import re
import unittest
from contextlib import chdir
from tempfile import TemporaryDirectory

from PIL import Image

from mmrag.challenge import read_jsonl, write_jsonl
from mmrag.rank import OUT, ROOT, combine, prioritize, run
from mmrag.region_search import crop_block, page_max
from mmrag.semantic_chunks import merge, units


class RegionTest(unittest.TestCase):
    def test_visual_guarantee_and_range(self):
        order = [6, 5, 4, 3, 2, 1, 0]
        self.assertEqual(prioritize("a graph", order, [0, 1], set()), [6, 5, 4, 1, 0])
        self.assertEqual(prioritize("first page", order, [5, 6], set())[0], 0)
        self.assertEqual(
            prioritize("Charts on first 5 pages", order, [5, 6], {1, 3, 6}),
            [3, 1, 4, 2, 0],
        )

    def test_crop_pdf_coordinates_and_margin(self):
        image = Image.new("RGB", (1000, 800))
        block = {"page_size": [500, 400], "bbox": [0, 0, 250, 200]}
        self.assertEqual(crop_block(image, block).size, (530, 424))

    def test_page_max_with_missing_regions(self):
        scores = page_max([0, 1, 2], [2, 0, 2], {"dense": [-0.4, -0.5, -0.1]})
        self.assertEqual(scores["dense"], [-0.5, None, -0.1])

    def test_crops_and_missing_text(self):
        scores = {c: [2, 1, 0] for c in ("dense", "sparse", "colbert", "visual")}
        chunks = {c: [None] * 3 for c in ("dense", "sparse", "colbert")}
        ids = list(range(3))
        self.assertEqual(combine("q", ids, scores, set(), {}, chunks), ids)
        scores["visual"] = [3, 0, 1]
        scores["dense"] = scores["sparse"] = scores["colbert"] = [1, 1, 1]
        self.assertEqual(
            combine("q", ids, scores, set(), {"visual": [None, 5, 0]}, {}),
            [1, 0, 2],
        )

    def test_topic_change_and_length_limit(self):
        parts = [(p, 100) for p in "abcdef"]
        result = list(merge(parts, [0.6, 0.1, 0.9, 0.8, 0.9]))
        self.assertEqual(result, ["a\n\nb", "c\n\nd\n\ne", "f"])
        self.assertEqual(list(merge([], [])), [])

    def test_long_ocr_preserved(self):
        def tokenizer(text, **kwargs):
            return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

        text = " ".join(str(i) for i in range(430))
        parts = list(units(text, tokenizer))
        self.assertEqual(" ".join(part for part, _ in parts), text)
        self.assertTrue(all(length <= 128 for _, length in parts))

    def test_rank_uses_cached_scores_by_question_and_checks_page_ids(self):
        with TemporaryDirectory() as work, chdir(work):
            write_jsonl(
                "data/dev.jsonl",
                [{"question_id": q, "question": q, "doc_id": "d"} for q in ["x", "y"]],
            )
            write_jsonl(
                "data/pages.jsonl",
                [{"doc_id": "d", "page_id": i, "blocks": []} for i in [0, 1]],
            )
            rows = [
                {"question_id": q, "doc_id": "d", "pages": [0, 1]} for q in ["x", "y"]
            ]
            write_jsonl(
                ROOT / "text/dev.scores.jsonl",
                [
                    dict(r, scores={c: [0, 0] for c in ("dense", "sparse", "colbert")})
                    for r in rows
                ],
            )
            visual = [
                dict(r, scores={"visual": s})
                for r, s in zip(rows, [[1, 0], [0, 1]], strict=True)
            ]
            write_jsonl(ROOT / "visual/dev.scores.jsonl", reversed(visual))
            for channel in ("crops", "chunks"):
                write_jsonl(
                    OUT / channel / "dev.scores.jsonl",
                    [dict(r, scores={}) for r in rows],
                )
            run("dev", "out.jsonl")
            self.assertEqual(
                [r["page_ids"] for r in read_jsonl("out.jsonl")], [[0, 1], [1, 0]]
            )
            visual[0]["pages"] = [1, 0]
            write_jsonl(ROOT / "visual/dev.scores.jsonl", visual)
            with self.assertRaisesRegex(ValueError, "Inconsistent visual scores"):
                run("dev", "out.jsonl")

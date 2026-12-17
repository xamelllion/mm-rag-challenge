import unittest

from bm25 import build_index, predict


class BM25Test(unittest.TestCase):
    def test_document_filter_empty_ocr_and_ties(self):
        pages = [
            {"doc_id": "a", "page_id": i, "ocr_text": "Table 4" if i == 5 else ""}
            for i in reversed(range(6))
        ]
        pages.append({"doc_id": "b", "page_id": 0, "ocr_text": ""})
        queries = [
            {"doc_id": "a", "question_id": "a1", "question": "TABLE4?"},
            {"doc_id": "b", "question_id": "b1", "question": "table 4"},
        ]
        self.assertEqual(list(predict(build_index(pages), queries)), [
            {"question_id": "a1", "page_ids": [5, 0, 1, 2, 3]},
            {"question_id": "b1", "page_ids": [0]},
        ])

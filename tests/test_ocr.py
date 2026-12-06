import json

import numpy as np
import pytest

ocronverter = pytest.importorskip("ocronverter")
from hwprint import annotate, ocr_words, textract_words  # noqa: E402

TEXTRACT = {
    "Blocks": [
        {
            "BlockType": "PAGE",
            "Id": "p",
            "Geometry": {
                "BoundingBox": {"Left": 0, "Top": 0, "Width": 1, "Height": 1},
                "Polygon": [{"X": 0, "Y": 0}, {"X": 1, "Y": 0}, {"X": 1, "Y": 1}, {"X": 0, "Y": 1}],
            },
            "Relationships": [{"Type": "CHILD", "Ids": ["l"]}],
        },
        {
            "BlockType": "LINE",
            "Id": "l",
            "Text": "hello",
            "Confidence": 99.0,
            "Geometry": {
                "BoundingBox": {"Left": 0.1, "Top": 0.1, "Width": 0.2, "Height": 0.05},
                "Polygon": [{"X": 0.1, "Y": 0.1}, {"X": 0.3, "Y": 0.1}, {"X": 0.3, "Y": 0.15}, {"X": 0.1, "Y": 0.15}],
            },
            "Relationships": [{"Type": "CHILD", "Ids": ["a"]}],
        },
        {
            "BlockType": "WORD",
            "Id": "a",
            "Text": "hello",
            "TextType": "PRINTED",
            "Confidence": 99.0,
            "Geometry": {
                "BoundingBox": {"Left": 0.1, "Top": 0.1, "Width": 0.2, "Height": 0.05},
                "Polygon": [{"X": 0.1, "Y": 0.1}, {"X": 0.3, "Y": 0.1}, {"X": 0.3, "Y": 0.15}, {"X": 0.1, "Y": 0.15}],
            },
        },
    ]
}

TESSERACT = {  # pytesseract.image_to_data(..., output_type=Output.DICT) shape, on a 200 x 100 image
    "level": [1, 2, 3, 4, 5, 5],
    "page_num": [1] * 6,
    "block_num": [0, 1, 1, 1, 1, 1],
    "par_num": [0, 0, 1, 1, 1, 1],
    "line_num": [0, 0, 0, 1, 1, 1],
    "word_num": [0, 0, 0, 0, 1, 2],
    "left": [0, 10, 10, 10, 10, 60],
    "top": [0, 10, 10, 10, 10, 10],
    "width": [200, 90, 90, 90, 40, 40],
    "height": [100, 15, 15, 15, 15, 15],
    "conf": [-1, -1, -1, -1, 96.0, 95.0],
    "text": ["", "", "", "", "Hello", "world"],
}


def test_textract_matches_builtin_helper():
    a = ocr_words(TEXTRACT, "textract", (1000, 1000))
    b = textract_words(TEXTRACT, (1000, 1000))
    assert [w["text"] for w in a] == [w["text"] for w in b] == ["hello"]
    assert np.allclose(a[0]["box"], b[0]["box"])


def test_tesseract_pixel_boxes():
    ws = ocr_words(json.dumps(TESSERACT), "tesseract", (200, 100))
    assert [w["text"] for w in ws] == ["Hello", "world"]
    assert np.allclose(ws[0]["box"], (10, 10, 50, 25)) and all(w["supported"] for w in ws)


class _FakeClf:
    def predict(self, image, boxes, **kw):
        return np.array([0.9] * len(boxes))


def test_annotate_writes_back_and_emits():
    from PIL import Image

    doc = annotate(_FakeClf(), Image.new("L", (200, 100), 255), TESSERACT, "tesseract")
    metas = [w.provider_meta.get("hwprint") for w in doc.iter_words()]
    assert metas[0] == {"p_handwritten": 0.9, "label": "handwritten"}
    assert ocronverter.emit(doc, "hocr")  # still emits to other formats

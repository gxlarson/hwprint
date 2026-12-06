import os

import numpy as np
from PIL import Image, ImageDraw

from hwprint import HWPrint, textract_words

MODEL = os.environ.get("HWPRINT_MODEL", "stefan-hf/hwprint")


def test_predict_shapes_and_range():
    clf = HWPrint.from_pretrained(MODEL, device="cpu")
    page = Image.new("L", (800, 300), 255)
    d = ImageDraw.Draw(page)
    d.text((50, 50), "Printed words on a page", fill=0)
    boxes = [(48, 48, 200, 64), (0, 0, 2, 2), (700, 250, 820, 320)]  # normal, tiny, partly off-page
    p = clf.predict(page, boxes)
    assert p.shape == (3,) and np.all((p >= 0) & (p <= 1))
    assert clf.predict(page, []).shape == (0,)
    assert clf.classify(page, boxes[:1])[0] in ("handwritten", "printed")


def test_textract_words():
    js = {
        "Blocks": [
            {
                "BlockType": "WORD",
                "Id": "a",
                "Text": "hello",
                "TextType": "PRINTED",
                "Geometry": {
                    "BoundingBox": {"Left": 0.1, "Top": 0.1, "Width": 0.2, "Height": 0.05},
                    "Polygon": [
                        {"X": 0.1, "Y": 0.1},
                        {"X": 0.3, "Y": 0.1},
                        {"X": 0.3, "Y": 0.15},
                        {"X": 0.1, "Y": 0.15},
                    ],
                },
            },
            {
                "BlockType": "WORD",
                "Id": "b",
                "Text": "sideways",
                "TextType": "PRINTED",
                "Geometry": {
                    "BoundingBox": {"Left": 0.5, "Top": 0.1, "Width": 0.02, "Height": 0.3},
                    "Polygon": [
                        {"X": 0.5, "Y": 0.4},
                        {"X": 0.5, "Y": 0.1},
                        {"X": 0.52, "Y": 0.1},
                        {"X": 0.52, "Y": 0.4},
                    ],
                },
            },
        ]
    }
    ws = textract_words(js, (1000, 1000))
    assert [w["supported"] for w in ws] == [True, False]
    assert np.allclose(ws[0]["box"], (100, 100, 300, 150))

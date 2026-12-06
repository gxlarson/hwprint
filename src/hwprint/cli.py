"""hwprint IMAGE --textract RESPONSE.json
hwprint IMAGE --ocr OUTPUT --format tesseract|google_vision|azure|hocr|easyocr|textract   (needs hwprint[ocr])

Scores every word and prints / writes: id, text, box, p_handwritten, label.
"""

import argparse
import csv
import json
import sys

from PIL import Image

from .model import DEFAULT_REPO, HWPrint, textract_words


def _load(path):
    s = open(path, encoding="utf-8").read()
    try:
        return json.loads(s)
    except ValueError:
        return s  # hOCR / TSV stay as text


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hwprint", description="Handwritten vs printed, per word.")
    ap.add_argument("image")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--textract", help="AWS Textract JSON for the image")
    src.add_argument("--ocr", help="OCR output of any engine ocronverter supports (use with --format)")
    ap.add_argument("--format", help="ocronverter format name for --ocr, e.g. tesseract, google_vision, azure, hocr")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hub repo id or local model directory")
    ap.add_argument("--device")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--csv", help="write results here instead of stdout")
    a = ap.parse_args(argv)
    im = Image.open(a.image)
    if a.textract:
        words = textract_words(a.textract, im.size)
    else:
        if not a.format:
            ap.error("--ocr needs --format")
        from .ocr import ocr_words

        words = ocr_words(_load(a.ocr), a.format, im.size)
    words = [w for w in words if w["supported"]]
    clf = HWPrint.from_pretrained(a.repo, device=a.device)
    p = clf.predict(im, [w["box"] for w in words])
    f = open(a.csv, "w", newline="") if a.csv else sys.stdout
    w = csv.writer(f)
    w.writerow(["id", "text", "x0", "y0", "x1", "y1", "p_handwritten", "label"])
    for wd, pi in zip(words, p):
        w.writerow(
            [
                wd["id"],
                wd["text"],
                *(round(v, 1) for v in wd["box"]),
                round(float(pi), 4),
                "handwritten" if pi > a.threshold else "printed",
            ]
        )


if __name__ == "__main__":
    main()

"""hwprint IMAGE --textract RESPONSE.json [--repo stefan-hf/hwprint] [--csv out.csv]

Scores every WORD of a Textract response and prints / writes: id, text, textract TextType, box, p_handwritten, label.
"""
import argparse
import csv
import sys

from PIL import Image

from .model import DEFAULT_REPO, HWPrint, textract_words


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hwprint", description="Handwritten vs printed, per word.")
    ap.add_argument("image")
    ap.add_argument("--textract", required=True, help="Textract JSON for the image")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hub repo id or local model directory")
    ap.add_argument("--device")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--csv", help="write results here instead of stdout")
    a = ap.parse_args(argv)
    im = Image.open(a.image)
    words = [w for w in textract_words(a.textract, im.size) if w["supported"]]
    clf = HWPrint.from_pretrained(a.repo, device=a.device)
    p = clf.predict(im, [w["box"] for w in words])
    f = open(a.csv, "w", newline="") if a.csv else sys.stdout
    w = csv.writer(f)
    w.writerow(["id", "text", "textract", "x0", "y0", "x1", "y1", "p_handwritten", "label"])
    for wd, pi in zip(words, p):
        w.writerow([wd["id"], wd["text"], wd["textract"], *(round(v, 1) for v in wd["box"]), round(float(pi), 4),
                    "handwritten" if pi > a.threshold else "printed"])


if __name__ == "__main__":
    main()

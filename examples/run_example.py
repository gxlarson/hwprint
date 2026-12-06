"""End-to-end example: page image + Textract OCR -> per-word handwritten/printed labels + an overlay picture.

python examples/run_example.py examples/page.jpg examples/page.textract.json --out examples/
"""

import argparse
import csv
import os

from PIL import Image, ImageDraw

from hwprint import HWPrint, textract_words

HW, PR, SKIP = (220, 40, 40), (40, 110, 220), (160, 160, 160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("textract")
    ap.add_argument("--out", default=".")
    ap.add_argument("--repo", default="stefan-hf/hwprint")
    a = ap.parse_args()

    page = Image.open(a.image)
    words = textract_words(a.textract, page.size)  # every WORD block, with a pixel box
    ok = [w for w in words if w["supported"]]  # rotated / vertical words are skipped
    clf = HWPrint.from_pretrained(a.repo)
    p = clf.predict(page, [w["box"] for w in ok])
    for w, pi in zip(ok, p):
        w["p_handwritten"] = float(pi)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "output.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["text", "x0", "y0", "x1", "y1", "p_handwritten", "label", "textract_texttype"])
        for w in words:
            pi = w.get("p_handwritten")
            label = "skipped (rotated)" if pi is None else ("handwritten" if pi > 0.5 else "printed")
            wr.writerow(
                [w["text"], *(round(v) for v in w["box"]), "" if pi is None else round(pi, 3), label, w["textract"]]
            )

    ov = page.convert("RGB")
    d = ImageDraw.Draw(ov)
    for w in words:
        pi = w.get("p_handwritten")
        col = SKIP if pi is None else (HW if pi > 0.5 else PR)
        d.rectangle([round(v) for v in w["box"]], outline=col, width=3 if col == HW else 2)
    ov.save(os.path.join(a.out, "overlay.png"))
    n_hw = sum(w.get("p_handwritten", 0) > 0.5 for w in ok)
    print(f"{len(words)} words: {n_hw} handwritten, {len(ok) - n_hw} printed, {len(words) - len(ok)} skipped")


if __name__ == "__main__":
    main()

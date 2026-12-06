# hwprint

[![CI](https://github.com/gxlarson/hwprint/actions/workflows/ci.yml/badge.svg)](https://github.com/gxlarson/hwprint/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/hwprint)](https://pypi.org/project/hwprint/)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fgxlarson%2Fhwprint%2Fmain%2Fpyproject.toml)](https://github.com/gxlarson/hwprint/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/gxlarson/hwprint/blob/main/LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-stefan--hf%2Fhwprint-yellow)](https://huggingface.co/stefan-hf/hwprint)

Classifies a word on a document page as **handwritten** or **printed**, given the page image and the word's
bounding box. It was built for de-identification pipelines that need to find handwriting without depending on a
commercial OCR service's text-type flag.

## Install and use

```bash
pip install hwprint
```

Code: [github.com/gxlarson/hwprint](https://github.com/gxlarson/hwprint) · Weights and model card:
[huggingface.co/stefan-hf/hwprint](https://huggingface.co/stefan-hf/hwprint)

```python
from PIL import Image
from hwprint import HWPrint

clf = HWPrint.from_pretrained("stefan-hf/hwprint")  # downloads ~130 MB of weights
page = Image.open("page.jpg")
boxes = [(412, 980, 655, 1032), (120, 140, 388, 170)]  # x0, y0, x1, y1 in page pixels
clf.predict(page, boxes)  # array of P(handwritten), e.g. [0.97, 0.02]
clf.classify(page, boxes)  # ['handwritten', 'printed']
```

Word boxes can come from any OCR or text detector. For AWS Textract output there is a helper and a CLI:

```python
from hwprint import textract_words

words = [w for w in textract_words("page.json", page.size) if w["supported"]]
p = clf.predict(page, [w["box"] for w in words])
```

```bash
hwprint page.jpg --textract page.json --csv out.csv
```

Pass the page at its original resolution; crops are taken and resized internally. Throughput is about 2,000
words/s on a GPU and about 30 words/s on CPU.

## Other OCR engines

With the optional extra, word boxes from Google Cloud Vision, Azure Document Intelligence, Tesseract, hOCR, EasyOCR
and Textract are read through [ocronverter](https://github.com/gxlarson/ocronverter) (Python 3.10+):

```bash
pip install "hwprint[ocr]"
```

```python
from hwprint import HWPrint, ocr_words, annotate

words = [w for w in ocr_words(tesseract_data, "tesseract", page.size) if w["supported"]]
p = clf.predict(page, [w["box"] for w in words])

# or classify and keep everything in ocronverter's neutral Document, then emit any format
import ocronverter

doc = annotate(clf, page, google_vision_json, "google_vision")  # word.provider_meta["hwprint"] = {p_handwritten, label}
hocr = ocronverter.emit(doc, "hocr")
```

```bash
hwprint page.jpg --ocr page.hocr --format hocr --csv out.csv
```

The model was trained on Textract word boxes. How other engines compare, on the 681 human-labelled RVL-CDIP words:

| engine | words found (of 681) | handwritten words found (of 363) | hwprint accuracy on found words |
|---|---|---|---|
| Textract | 681* | 363* | 98.4% (on the same 434 words as Tesseract) |
| Tesseract 4.1.1 | 434 | 187 | 96.5% |

\* The labelled words were sampled from Textract's words, so Textract finds all of them by construction.
Tesseract misses about half of the handwriting entirely, and hwprint cannot label a word the OCR never found. Google
Vision, Azure and hOCR output have not been evaluated. EasyOCR returns whole lines rather than words, so expect
weaker results; long boxes are scored on their first 8 heights only.

## Example: page image + OCR → labels

The `examples/` folder has a complete run on one RVL-CDIP test page (a 1984 billboard inspection form):

| file | what it is |
|---|---|
| `page.jpg` | input: the scanned page |
| `page.textract.json` | input: the AWS Textract response for the page (only the word boxes are used) |
| `run_example.py` | the script below, end to end |
| `output.csv` | output: one row per word with its box, P(handwritten) and label |
| `overlay.png` | output: the page with handwritten words boxed in red and printed words in blue |

```bash
python examples/run_example.py examples/page.jpg examples/page.textract.json --out examples/
# 110 words: 33 handwritten, 77 printed, 0 skipped
```

![Top of the example page: printed field labels in blue boxes, handwritten entries in red](https://huggingface.co/stefan-hf/hwprint/resolve/main/examples/overlay_detail.png)

First rows of `output.csv`:

| text | x0 | y0 | x1 | y1 | p_handwritten | label |
|---|---|---|---|---|---|---|
| FIELDMAN | 475 | 17 | 541 | 31 | 0.021 | printed |
| Jerry | 543 | 7 | 614 | 49 | 0.964 | handwritten |
| Cathey | 621 | 7 | 694 | 51 | 0.957 | handwritten |
| DATE | 506 | 48 | 541 | 61 | 0.021 | printed |
| 7/10/84 | 603 | 36 | 676 | 70 | 0.961 | handwritten |
| *INSPECTION | 411 | 77 | 501 | 92 | 0.024 | printed |
| CONTRACT | 85 | 108 | 154 | 121 | 0.024 | printed |
| LANO | 173 | 96 | 238 | 123 | 0.960 | handwritten |

The `text` column is Textract's transcription; hwprint only decides handwritten vs printed. On this page it agrees
with Textract's own `TextType` on all 110 words.

## Model

Two ResNet-18 ensembles (3 seeds each), with probabilities averaged:

| input | crop | canvas |
|---|---|---|
| word | box + 15% of its height on each side | 64 × 256 |
| context | box + 1 height above and below, 3 heights left and right; extra channel marks the box | 96 × 288 |

Words wider than 8× their height (URLs, emails) are scored on their first 8 heights only.

## Label definition

- **Handwritten**: made with a pen. All signatures count, including autopen.
- **Printed**: machine-produced in any font, including script and handwriting-style fonts, stamps, and display type.

## Training data

- **RVL-CDIP** ([Harley et al., 2015](https://adamharley.com/rvl-cdip/)), train split only: about 17,000 word crops
  from scanned 1980s–1990s tobacco-industry documents (IIT-CDIP). Labels come from AWS Textract's word-level
  `TextType`, so they are noisy. Pages with near-duplicates across RVL-CDIP splits were excluded from validation and test.
- About 13,000 synthetic printed words: real RVL-CDIP text rendered in Google Fonts (OFL), as plain lines, table
  cells, map labels and rubber stamps, then degraded to look like old scans or modern photos. Handwriting-style
  fonts were left out because they imitate print-style handwriting too closely.
- Augmentation: grey or tinted paper, low contrast, uneven lighting, blur, noise, reverse video.

## Evaluation

All numbers use human labels; words a person could not call either way were excluded.

| test set | hwprint | Textract |
|---|---|---|
| RVL-CDIP test, 681 words (half Textract-handwritten, half Textract-printed) | **97.9%** | 94.9% |
| ↳ handwritten words found, of 363 | **352** | 335 |
| RVL-CDIP-N, 200 random Textract-handwritten words | 194 / 200 | 198 / 200 |
| RVL-CDIP-N, 200 random Textract-printed words | 200 / 200 | 200 / 200 |
| RVL-CDIP-N, 134 words where Textract and an earlier model disagreed | 86 | 113 |

RVL-CDIP-O (2,915 out-of-distribution pages, 793k words): hwprint calls 1,171 words handwritten. In a random sample of
those calls, 35% (95% CI 27–44%) were handwritten, and 38% of those were words Textract labelled printed. Textract
calls 342 words handwritten, and nearly all of them are.

## Limitations

- **Latin script only.** Training data is almost entirely English, and synthetic fonts were limited to ones with Latin
  glyphs. It is untested on Arabic, Hebrew, Chinese, Japanese, Korean, Indic (Devanagari, Bengali, Tamil, ...), Thai,
  Cyrillic, Greek and other scripts. Cursive-looking printed scripts may be called handwritten: in out-of-distribution
  checks, printed Arabic words were among its false alarms. Validate on your own documents before relying on it.
- Best on grayscale scans like RVL-CDIP. On modern, colourful or photographed documents it finds handwriting
  Textract misses but also raises false alarms on logos, text over photos, maps, chart labels, bridge diagrams
  and display fonts.
- Upright text only. `textract_words` marks rotated and vertical words as unsupported.
- Very short words (1–2 characters) and isolated digits are the least reliable.
- Labels come from a commercial OCR system, so the model has absorbed some of its biases.
- For de-identification where missing handwriting is the costly error, consider flagging a word if either this
  model or your OCR engine calls it handwritten.

## License

MIT, for code and weights. The training images come from RVL-CDIP; check its terms for your use.

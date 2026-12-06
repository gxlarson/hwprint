"""Word boxes from any OCR engine supported by ocronverter (pip install "hwprint[ocr]").

ocronverter parses Textract, Google Vision, Azure Document Intelligence, Tesseract, hOCR and EasyOCR output into one
neutral Document with page-normalized geometry; these helpers turn its words into pixel boxes for HWPrint.predict and
can write the predictions back onto the Document, which can then be emitted in any supported format.
"""

import math


def _ocronverter():
    try:
        import ocronverter
    except ImportError as e:  # pragma: no cover
        raise ImportError('ocr_words needs ocronverter: pip install "hwprint[ocr]" (Python 3.10+)') from e
    return ocronverter


def _as_document(ocr_output, fmt):
    ocv = _ocronverter()
    from ocronverter.model import Document

    if isinstance(ocr_output, Document):
        return ocr_output
    if fmt is None:
        raise ValueError("fmt is required unless ocr_output is already an ocronverter Document")
    return ocv.parse(ocr_output, fmt)


def _words_of_page(doc, page):
    p = doc.pages[page]
    for block in p.blocks:
        for line in block.lines:
            yield from line.words


def ocr_words(ocr_output, fmt=None, image_size=None, page=0, skip_rotated=True):
    """Words of one page as dicts with a pixel box, ready for HWPrint.predict.

    ocr_output: raw engine output (dict, JSON string, list, hOCR string) or an ocronverter Document
    fmt:        ocronverter format name, e.g. "textract", "tesseract", "google_vision", "azure", "hocr", "easyocr"
    image_size: (width, height) of the page image the boxes refer to

    Each dict has id, text, box (x0, y0, x1, y1 in pixels), confidence (0-1), supported, and word (the ocronverter
    Word, for writing results back). With skip_rotated, words whose baseline is rotated >= 45 degrees or tall narrow
    boxes of 3+ characters get supported=False: the model was trained and evaluated on upright words only.
    """
    if image_size is None:
        raise ValueError("image_size=(width, height) of the page image is required")
    doc = _as_document(ocr_output, fmt)
    W, H = image_size
    out = []
    for i, w in enumerate(_words_of_page(doc, page)):
        g = w.geometry
        if g is None:
            continue
        b = g.bbox
        x0, y0 = max(0.0, b.left * W), max(0.0, b.top * H)
        x1, y1 = min(W, (b.left + b.width) * W), min(H, (b.top + b.height) * H)
        ok = x1 - x0 >= 4 and y1 - y0 >= 4
        if skip_rotated and ok:
            pts = g.polygon
            if len(pts) >= 2:
                ang = math.degrees(math.atan2((pts[1].y - pts[0].y) * H, (pts[1].x - pts[0].x) * W))
                ok = abs(ang) < 45
            ok = ok and not (len(w.text) >= 3 and (y1 - y0) > 1.5 * (x1 - x0))
        out.append(
            {
                "id": w.id if w.id is not None else str(i),
                "text": w.text,
                "box": (x0, y0, x1, y1),
                "confidence": w.confidence,
                "supported": ok,
                "word": w,
            }
        )
    return out


def annotate(clf, image, ocr_output, fmt=None, page=0, threshold=0.5, key="hwprint", **predict_kw):
    """Classify every supported word of one page and store the result on the ocronverter Document.

    Sets word.provider_meta[key] = {"p_handwritten": float, "label": "handwritten" | "printed"} (unsupported words
    are left untouched) and returns the Document, so it can be emitted in any format with ocronverter.emit.
    """
    from PIL import Image

    if not hasattr(image, "size"):
        image = Image.open(image)
    doc = _as_document(ocr_output, fmt)
    words = [w for w in ocr_words(doc, image_size=image.size, page=page) if w["supported"]]
    p = clf.predict(image, [w["box"] for w in words], **predict_kw)
    for w, pi in zip(words, p):
        w["word"].provider_meta[key] = {
            "p_handwritten": round(float(pi), 4),
            "label": "handwritten" if pi > threshold else "printed",
        }
    return doc

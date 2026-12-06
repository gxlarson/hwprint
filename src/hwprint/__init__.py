"""hwprint: handwritten-vs-printed classification of words on document pages."""

from .model import HWPrint, textract_words
from .ocr import annotate, ocr_words

__all__ = ["HWPrint", "textract_words", "ocr_words", "annotate"]
__version__ = "0.2.0"

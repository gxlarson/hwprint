"""hwprint: handwritten-vs-printed classification of words on document pages."""
from .model import HWPrint, textract_words

__all__ = ["HWPrint", "textract_words"]
__version__ = "0.1.0"

"""tickword: tokenization of chat and note text with relative-date resolution."""

from tickword.anchors import AnchorRegistry, default_registry
from tickword.tokenizer import StampTokenizer

__all__ = ["AnchorRegistry", "StampTokenizer", "default_registry"]

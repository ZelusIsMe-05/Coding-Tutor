"""Read and write span layers in a minimal tab-separated stand-off format.

Each non-empty line is ``start<TAB>end<TAB>label``; lines starting with '#' are comments.
"""

from typing import Iterable, List

from scrivener.layers import SpanLayer


def read_layer(name: str, text: str, tagset: Iterable[str], lines: Iterable[str]) -> SpanLayer:
    """Build a layer from stand-off lines; invalid rows raise the layer's AnnotationError."""
    layer = SpanLayer(name, text, tagset)
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        start, end, label = line.split("\t")
        layer.add(int(start), int(end), label)
    return layer


def write_layer(layer: SpanLayer) -> List[str]:
    """Serialize a layer to stand-off lines in document order."""
    return [f"{start}\t{end}\t{label}" for start, end, label, _ in layer.to_rows()]

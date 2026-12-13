"""Span-level scoring for nested entity annotations.

An annotation is a dict {"label": str, "start": int, "end": int, "children": [...]} with an
exclusive end offset; the optional children are annotations nested inside it.
"""

from typing import Dict, List, Mapping, Sequence, Tuple

Span = Tuple[str, int, int]

PARTIAL = 0.5


def overlap_credit(gold: Span, pred: Span) -> float:
    """Credit a predicted (label, start, end) span earns against a gold span.

    1.0 for the same label and boundaries; PARTIAL for the same boundaries with another
    label, or for the same label with overlapping but different boundaries; 0.0 otherwise.
    """
    same_label = gold[0] == pred[0]
    same_bounds = gold[1:] == pred[1:]
    if same_label and same_bounds:
        return 1.0
    overlaps = gold[1] < pred[2] and pred[1] < gold[2]
    if same_bounds or (same_label and overlaps):
        return PARTIAL
    return 0.0


def depth_weight(depth: int) -> float:
    """Weight of an annotation nested depth levels deep: 1 at the top level, halved per level."""
    return 0.5 ** depth


def nested_span_f1(gold: Sequence[Mapping], predicted: Sequence[Mapping]) -> Dict[str, float]:
    """
    Scores predicted nested entity annotations against gold ones. Every annotation, at any depth of nesting, counts as one (label, start, end) span. Each predicted span earns the best credit it can get against any gold span under the project's partial-match scheme, and each gold span likewise against the predicted spans. Precision is the weighted average credit of the predicted spans and recall that of the gold spans, every span being weighted by the project's depth weighting for how deeply it sits in its own annotation tree (top-level annotations have depth 0). F1 is the harmonic mean of the two, or 0.0 when both are 0.0. When neither side has any span all three scores are 1.0; otherwise precision is 0.0 without predicted spans and recall is 0.0 without gold spans. Raises ValueError for an annotation whose start is negative or whose end is not after its start.

    Input-Output Arguments
    :param gold: Sequence[Mapping]. The top-level gold annotations, each possibly with "children".
    :param predicted: Sequence[Mapping]. The top-level predicted annotations, in the same format.
    :return: Dict[str, float]. The scores under the keys "precision", "recall" and "f1".
    """
    def flatten(nodes: Sequence[Mapping], depth: int, out: List[tuple]) -> List[tuple]:
        for node in nodes:
            span = (node["label"], node["start"], node["end"])
            if span[1] < 0 or span[2] <= span[1]:
                raise ValueError(f"invalid span {span}")
            out.append((span, depth))
            flatten(node.get("children", []), depth + 1, out)
        return out

    gold_spans = flatten(gold, 0, [])
    pred_spans = flatten(predicted, 0, [])
    if not gold_spans and not pred_spans:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    precision = recall = 0.0
    if pred_spans:
        earned = sum(depth_weight(depth) * max((overlap_credit(g, span) for g, _ in gold_spans), default=0.0)
                     for span, depth in pred_spans)
        precision = earned / sum(depth_weight(depth) for _, depth in pred_spans)
    if gold_spans:
        earned = sum(depth_weight(depth) * max((overlap_credit(span, p) for p, _ in pred_spans), default=0.0)
                     for span, depth in gold_spans)
        recall = earned / sum(depth_weight(depth) for _, depth in gold_spans)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def macro_average(results: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """Unweighted mean of per-document score dicts; all zeros for an empty list."""
    keys = ("precision", "recall", "f1")
    if not results:
        return {key: 0.0 for key in keys}
    return {key: sum(r[key] for r in results) / len(results) for key in keys}

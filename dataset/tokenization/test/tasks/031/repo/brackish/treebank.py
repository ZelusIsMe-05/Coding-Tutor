"""Treebank token conventions: escaped tokens, bracketed trees and the plain tokens they hold."""

import re
from typing import Iterator, List, NamedTuple, Tuple, Union

# Treebank files replace characters that would clash with the bracket syntax or with quoting.
_ESCAPED_TO_RAW = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
    "``": '"',
    "''": '"',
}
_RAW_TO_ESCAPED = {"(": "-LRB-", ")": "-RRB-", "[": "-LSB-", "]": "-RSB-", "{": "-LCB-", "}": "-RCB-"}

# Labels of subtrees that hold no real token: empty elements and disfluency markers.
SILENT_LABELS = frozenset({"-NONE-", "-DFL-"})

_ATOM = re.compile(r"\(|\)|[^\s()]+")


class TreebankSyntaxError(ValueError):
    """Raised when a bracketed string is not a well-formed tree."""


class Tree(NamedTuple):
    """A labelled node; each child is either a Tree or a leaf token string."""

    label: str
    children: Tuple[Union["Tree", str], ...]


def unescape_token(token: str) -> str:
    """Convert a treebank token back to raw text.

    Bracket codes such as -LRB- become the bracket, `` and '' become a straight double
    quote, and backslash escapes are removed from '\\/' and '\\*' ('1\\/2' -> '1/2').
    """
    if token in _ESCAPED_TO_RAW:
        return _ESCAPED_TO_RAW[token]
    return token.replace("\\/", "/").replace("\\*", "*")


def escape_token(token: str) -> str:
    """Convert a raw token to treebank notation (brackets, slashes and asterisks only)."""
    if token in _RAW_TO_ESCAPED:
        return _RAW_TO_ESCAPED[token]
    return token.replace("/", "\\/").replace("*", "\\*")


def _read(atoms: List[str], pos: int) -> Tuple[Tree, int]:
    """Read the subtree whose opening bracket is atoms[pos]; return it and the position after it."""
    if pos >= len(atoms) or atoms[pos] != "(":
        raise TreebankSyntaxError(f"expected '(' at atom {pos}")
    pos += 1
    label = "ROOT"
    if pos < len(atoms) and atoms[pos] not in ("(", ")"):
        label = atoms[pos]
        pos += 1
    children: List[Union[Tree, str]] = []
    while pos < len(atoms):
        atom = atoms[pos]
        if atom == ")":
            return Tree(label, tuple(children)), pos + 1
        if atom == "(":
            child, pos = _read(atoms, pos)
            children.append(child)
        else:
            children.append(atom)
            pos += 1
    raise TreebankSyntaxError("unbalanced brackets")


def parse_tree(text: str) -> Tree:
    """Parse one bracketed tree such as '(S (NP (DT the) (NN cat)))'.

    An unlabelled outer bracket, as in '( (S ...) )', gets the label 'ROOT'.
    """
    atoms = _ATOM.findall(text)
    tree, end = _read(atoms, 0)
    if end != len(atoms):
        raise TreebankSyntaxError("text continues after the tree")
    return tree


def preterminals(tree: Tree) -> Iterator[Tuple[str, str]]:
    """Yield (tag, token) for every node that directly holds a leaf, left to right, as written."""
    for child in tree.children:
        if isinstance(child, str):
            yield tree.label, child
        else:
            yield from preterminals(child)


def surface_tokens(tree: Tree, keep_silent: bool = False) -> List[str]:
    """
    Lists the tokens of a parsed tree as a reader would see them, from left to right. Every leaf is converted from treebank notation back to plain text. Subtrees whose label marks material that was never actually written or spoken, as defined by the annotation scheme, contribute no tokens, unless keep_silent is true, in which case their leaves are kept and converted like the others. A tree that is itself such a subtree gives an empty list when keep_silent is false.

    Input-Output Arguments
    :param tree: Tree. The parsed tree or subtree.
    :param keep_silent: bool, optional. Whether to keep the leaves of subtrees that hold no real token. Defaults to False.
    :return: List[str]. The plain-text tokens in reading order.
    """
    if tree.label in SILENT_LABELS and not keep_silent:
        return []
    tokens: List[str] = []
    for child in tree.children:
        if isinstance(child, str):
            tokens.append(unescape_token(child))
        else:
            tokens.extend(surface_tokens(child, keep_silent))
    return tokens


def render_tree(tree: Tree) -> str:
    """Write a tree back in single-line bracketed notation; leaves are written unchanged."""
    parts = [tree.label]
    for child in tree.children:
        parts.append(child if isinstance(child, str) else render_tree(child))
    return "(" + " ".join(parts) + ")"


def detokenize(tokens: List[str]) -> str:
    """Join plain tokens into text, without a space before closing punctuation or after an opening bracket."""
    text = ""
    for token in tokens:
        if text and not text.endswith(("(", "[", "{")) and token not in {".", ",", ";", ":", "!", "?", ")", "]", "}"} \
                and not token.startswith("'"):
            text += " "
        text += token
    return text

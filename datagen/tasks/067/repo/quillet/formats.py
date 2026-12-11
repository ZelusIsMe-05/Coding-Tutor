"""Text layouts used when quillet prints tokens for reviewers and diff tools."""

from string import Template

# First line of a token sheet; placeholders: doc_id, count.
SHEET_HEADER = Template("# sheet $doc_id ($count tokens)")

# One token per sheet line; str.format fields: index, start, end, kind, form.
SHEET_ROW = "{index:03d}|{start}-{end}|{kind}|{form}"

# Shown in place of a URL when links are masked.
URL_MASK = "<link>"

# Printed above each sentence by the pretty printer; placeholder: number.
SENTENCE_BANNER = Template("== sentence $number ==")

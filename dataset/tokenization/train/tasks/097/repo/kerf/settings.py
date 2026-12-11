"""Limits shared by kerf's tokenizer and index writer.

The values were tuned on the project's sample of forum posts; change them here,
never in the code that reads them.
"""

#: Longest term the index stores; longer words are cut into pieces of this size.
MAX_TERM_CHARS = 12

#: Documents with more terms than this are truncated by the index writer.
MAX_TERMS_PER_DOC = 5000

#: Terms found in fewer documents than this are left out of the vocabulary dump.
MIN_DOC_FREQ = 2

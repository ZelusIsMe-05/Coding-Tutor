"""Term-weighting functions used to rank documents.

The BM25 parameters below were tuned on our short-document collections and
differ from the textbook defaults on purpose.
"""

import math

K1 = 1.5
B = 0.6


def smoothed_idf(df: int, n_docs: int) -> float:
    """Inverse document frequency ln((n_docs + 1) / (df + 0.5)); positive for any df <= n_docs."""
    return math.log((n_docs + 1) / (df + 0.5))


def bm25_weight(tf: int, df: int, doc_len: int, avg_len: float, n_docs: int) -> float:
    """BM25 weight of one term in one document, with k1=1.5, b=0.6 and the smoothed idf.

    weight = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))
    """
    norm = K1 * (1.0 - B + B * doc_len / avg_len)
    return smoothed_idf(df, n_docs) * tf * (K1 + 1.0) / (tf + norm)


def tf_idf_weight(tf: int, df: int, n_docs: int) -> float:
    """Log-scaled tf-idf, (1 + ln tf) * smoothed idf; zero when the term is absent."""
    if tf <= 0:
        return 0.0
    return (1.0 + math.log(tf)) * smoothed_idf(df, n_docs)

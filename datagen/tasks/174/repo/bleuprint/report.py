"""Human-readable summaries of corpus BLEU scorers."""

from bleuprint.corpus import CorpusBleu


def summary_line(scorer: CorpusBleu) -> str:
    """Format a scorer as 'BLEU = 34.12 61.0/40.2/28.9/20.1 (ratio = 0.982)', like common toolkits."""
    precisions = "/".join(f"{100 * p:.1f}" for p in scorer.precisions())
    return f"BLEU = {scorer.bleu:.2f} {precisions} (ratio = {scorer.length_ratio:.3f})"

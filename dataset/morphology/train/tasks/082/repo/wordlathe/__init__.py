"""wordlathe: affix stripping and word-family statistics for frequency lexicons."""

from wordlathe.affixes import SuffixStat, split_suffix, stem, suffix_profile
from wordlathe.units import per_million

__all__ = ["SuffixStat", "per_million", "split_suffix", "stem", "suffix_profile"]

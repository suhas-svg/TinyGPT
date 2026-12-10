"""Pre-split regex patterns for byte-level BPE.

Merges never cross the chunk boundaries these patterns produce.
"""

# GPT-4 (cl100k) style split pattern, with one change: combining marks (\p{M})
# are treated as letters. Indic scripts such as Devanagari and Tamil write vowel
# signs and viramas as combining marks; without this, "हिन्दी" would be cut into
# many tiny chunks and BPE could never learn whole-syllable tokens.
LETTER = r"\p{L}\p{M}"

GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)"""
    rf"""|[^\r\n{LETTER}\p{{N}}]?+[{LETTER}]+"""
    r"""|\p{N}{1,3}"""
    rf"""| ?[^\s{LETTER}\p{{N}}]++[\r\n]*"""
    r"""|\s*[\r\n]"""
    r"""|\s+(?!\S)"""
    r"""|\s+"""
)

# Original GPT-2 pattern, kept for reference and experiments.
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

DEFAULT_PATTERN = GPT4_SPLIT_PATTERN

SPECIAL_TOKENS = ("<|endoftext|>", "<|pad|>")

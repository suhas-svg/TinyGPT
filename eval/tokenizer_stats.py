"""Tokenizer metrics: compression ratio (UTF-8 bytes per token) and per-language coverage.

    python -m eval.tokenizer_stats --tokenizer data/tinystories/tokenizer.json \
        --lang english=samples/en.txt --lang hindi=samples/hi.txt --lang tamil=samples/ta.txt
    python -m eval.tokenizer_stats --tokenizer data/shakespeare/tokenizer.json --data-dir data/shakespeare
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import load_meta  # noqa: E402
from eval.util import write_result  # noqa: E402
from tokenizer import BPETokenizer  # noqa: E402


def stats(tok: BPETokenizer, text: str) -> dict:
    ids = tok.encode_ordinary(text)
    nbytes = len(text.encode("utf-8"))
    words = len(text.split())
    return {
        "chars": len(text),
        "bytes": nbytes,
        "tokens": len(ids),
        "bytes_per_token": nbytes / max(1, len(ids)),
        "chars_per_token": len(text) / max(1, len(ids)),
        "tokens_per_word": len(ids) / max(1, words),
        "byte_fallback_tokens": sum(1 for i in ids if i < 256),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument(
        "--data-dir", help="report the validation-split compression ratio from meta.json"
    )
    ap.add_argument("--lang", action="append", default=[], help="name=path of a text sample")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    tok = BPETokenizer.load(args.tokenizer)
    res = {"tokenizer": args.tokenizer, "vocab_size": tok.vocab_size, "hash": tok.hash()}
    if args.data_dir:
        m = load_meta(args.data_dir)
        res["val_bytes_per_token"] = m["val_bytes"] / max(1, m["val_tokens"] - m["val_docs"])
    langs = {}
    for spec in args.lang:
        name, _, path = spec.partition("=")
        with open(path, encoding="utf-8") as f:
            langs[name] = stats(tok, f.read())
    if langs:
        res["languages"] = langs
    write_result(res, args.out, "tokenizer", args.tokenizer)


if __name__ == "__main__":
    main()

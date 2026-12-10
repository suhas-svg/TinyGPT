"""Tokenize a corpus once into flat uint16 arrays (train.bin, val.bin) plus meta.json.

Examples
    python -m data.prepare --dataset shakespeare --vocab-size 4096
    python -m data.prepare --dataset tinystories --vocab-size 8192 --workers 8
    python -m data.prepare --dataset text --input my_corpus/ --out data/domain \
        --tokenizer data/tinystories/tokenizer.json     # reuse the base model's tokenizer
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.request
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizer import BPETokenizer  # noqa: E402

URLS = {
    "shakespeare": {
        "input.txt": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    },
    "tinystories": {
        "TinyStories-train.txt": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
        "TinyStories-valid.txt": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
    },
}
EOT = "<|endoftext|>"


def normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def download(dataset: str, raw_dir: str) -> None:
    os.makedirs(raw_dir, exist_ok=True)
    for name, url in URLS[dataset].items():
        path = os.path.join(raw_dir, name)
        if os.path.exists(path):
            continue
        print(f"downloading {url}")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)


def read(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return normalize(f.read())


def split_docs(text: str, sep: str | None) -> list[str]:
    if sep is None:
        return [text] if text.strip() else []
    return [d.strip("\n") for d in text.split(sep) if d.strip()]


def load_documents(args) -> tuple[list[str], list[str]]:
    """Return (train_docs, val_docs)."""
    rng = random.Random(args.seed)
    if args.dataset == "shakespeare":
        raw = args.input or os.path.join(args.raw_dir, "shakespeare")
        if not args.input:
            download("shakespeare", raw)
        path = raw if os.path.isfile(raw) else os.path.join(raw, "input.txt")
        text = read(path)
        # One document; last 10% as validation, cut at a line boundary.
        cut = text.rfind("\n", 0, int(len(text) * (1 - args.val_frac))) + 1
        return [text[:cut]], [text[cut:]]

    if args.dataset == "tinystories":
        raw = args.input or os.path.join(args.raw_dir, "tinystories")
        if not args.input:
            download("tinystories", raw)
        train = split_docs(read(os.path.join(raw, "TinyStories-train.txt")), EOT)
        val = split_docs(read(os.path.join(raw, "TinyStories-valid.txt")), EOT)
        rng.shuffle(train)
        return train, val

    # Generic text corpus: a file or a directory of files.
    if not args.input:
        raise SystemExit("--input is required for --dataset text")
    paths = []
    if os.path.isdir(args.input):
        for root, _, files in os.walk(args.input):
            paths += [os.path.join(root, f) for f in sorted(files) if f.endswith(args.ext)]
    else:
        paths = [args.input]
    docs: list[str] = []
    for p in sorted(paths):
        docs += split_docs(read(p), args.doc_sep)
    if len(docs) < 2:
        raise SystemExit("need at least 2 documents to make a train/validation split")
    rng.shuffle(docs)
    n_val = max(1, int(len(docs) * args.val_frac))
    return docs[n_val:], docs[:n_val]


def tokenizer_sample(docs: list[str], max_mb: float, seed: int) -> str:
    """Up to max_mb of text, sampled uniformly by document."""
    order = list(range(len(docs)))
    random.Random(seed).shuffle(order)
    budget = int(max_mb * 1e6)
    picked, size = [], 0
    for i in order:
        d = docs[i]
        if size >= budget:
            break
        d = d[: budget - size] if len(docs) == 1 else d
        picked.append(d)
        size += len(d.encode("utf-8"))
    return "\n".join(picked)


_WORKER_TOK: BPETokenizer | None = None


def _init_worker(tok_dict: dict) -> None:
    global _WORKER_TOK
    _WORKER_TOK = BPETokenizer.from_dict(tok_dict)


def _encode_docs(docs: list[str]) -> np.ndarray:
    tok = _WORKER_TOK
    out: list[int] = []
    for d in docs:
        out.extend(tok.encode_ordinary(d))
        out.append(tok.eot_id)
    return np.asarray(out, dtype=np.uint16)


def encode_split(docs, tok, path, workers, batch_docs=256) -> int:
    batches = [docs[i : i + batch_docs] for i in range(0, len(docs), batch_docs)]
    # A single huge document (Shakespeare) is split by lines so workers can share it.
    if len(docs) == 1 and len(docs[0]) > 1_000_000:
        lines = docs[0].splitlines(keepends=True)
        step = 2000
        pieces = ["".join(lines[i : i + step]) for i in range(0, len(lines), step)]
        batches = None
    n = 0
    t0 = time.time()
    with open(path, "wb") as f:
        if batches is None:
            # Encode pieces, append a single EOT at the very end of the document.
            with Pool(workers, _init_worker, (tok.to_dict(),)) as pool:
                for arr in pool.imap(_encode_pieces, pieces):
                    f.write(arr.tobytes())
                    n += len(arr)
            np.asarray([tok.eot_id], dtype=np.uint16).tofile(f)
            n += 1
        else:
            with Pool(workers, _init_worker, (tok.to_dict(),)) as pool:
                for k, arr in enumerate(pool.imap(_encode_docs, batches)):
                    f.write(arr.tobytes())
                    n += len(arr)
                    if (k + 1) % 200 == 0:
                        print(f"  {path}: {n:,} tokens ({n / (time.time() - t0):,.0f} tok/s)")
    return n


def _encode_pieces(text: str) -> np.ndarray:
    return np.asarray(_WORKER_TOK.encode_ordinary(text), dtype=np.uint16)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=["shakespeare", "tinystories", "text"], required=True)
    ap.add_argument("--input", help="raw file or directory (downloads if omitted)")
    ap.add_argument("--out", help="output directory (default data/<dataset>)")
    ap.add_argument("--raw-dir", default=os.path.join("data", "raw"))
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--tokenizer", help="reuse an existing tokenizer.json instead of training")
    ap.add_argument("--sample-mb", type=float, default=100.0)
    ap.add_argument("--val-frac", type=float, default=None)
    ap.add_argument("--doc-sep", default=None, help="document separator inside text files")
    ap.add_argument("--ext", default=".txt", help="file extension when --input is a directory")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)
    if args.val_frac is None:
        args.val_frac = 0.10 if args.dataset == "shakespeare" else 0.05
    out = args.out or os.path.join("data", args.dataset)
    os.makedirs(out, exist_ok=True)

    train_docs, val_docs = load_documents(args)
    print(f"{len(train_docs):,} train docs, {len(val_docs):,} val docs")

    tok_path = os.path.join(out, "tokenizer.json")
    if args.tokenizer:
        tok = BPETokenizer.load(args.tokenizer)
        print(f"reusing tokenizer {args.tokenizer} (vocab {tok.vocab_size})")
    else:
        sample = tokenizer_sample(train_docs, args.sample_mb, args.seed)  # train split only
        print(f"training tokenizer on {len(sample.encode('utf-8')) / 1e6:.1f} MB ...")
        t0 = time.time()
        tok = BPETokenizer()
        tok.train(sample, args.vocab_size, verbose=True)
        print(f"tokenizer trained in {time.time() - t0:.0f}s")
    tok.save(tok_path)

    n_train = encode_split(train_docs, tok, os.path.join(out, "train.bin"), args.workers)
    n_val = encode_split(val_docs, tok, os.path.join(out, "val.bin"), args.workers)

    h = hashlib.sha256()
    for d in train_docs + ["\x00split\x00"] + val_docs:
        h.update(d.encode("utf-8"))
    val_bytes = sum(len(d.encode("utf-8")) for d in val_docs)
    train_bytes = sum(len(d.encode("utf-8")) for d in train_docs)
    meta = {
        "dataset": args.dataset,
        "vocab_size": tok.vocab_size,
        "eot_id": tok.eot_id,
        "pad_id": tok.pad_id,
        "train_tokens": n_train,
        "val_tokens": n_val,
        "train_bytes": train_bytes,
        "val_bytes": val_bytes,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "tokenizer_hash": tok.hash(),
        "dataset_hash": h.hexdigest()[:16],
        "compression_bytes_per_token": round(val_bytes / max(1, n_val - len(val_docs)), 3),
    }
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

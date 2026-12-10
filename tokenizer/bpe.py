"""Byte-level BPE tokenizer with regex pre-splitting, written from scratch.

Token ids:
    0..255                      raw bytes
    256..256+len(merges)-1      merged tokens, in merge (rank) order
    after that                  special tokens (<|endoftext|>, <|pad|>)
"""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Iterable

import regex as re

from .patterns import DEFAULT_PATTERN, SPECIAL_TOKENS

FORMAT_VERSION = 1
_ENCODE_CACHE_MAX = 200_000


def _merge_ids(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` (left to right) with `new_id`."""
    out: list[int] = []
    i, n = 0, len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(
        self,
        pattern: str = DEFAULT_PATTERN,
        special_tokens: Iterable[str] = SPECIAL_TOKENS,
    ) -> None:
        self.pattern = pattern
        self._compiled = re.compile(pattern)
        self._special_names = list(special_tokens)
        self.merges: dict[tuple[int, int], int] = {}
        self._rebuild()

    # ------------------------------------------------------------------ state
    def _rebuild(self) -> None:
        """Recompute vocab bytes and special-token ids from the merge table."""
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special_tokens: dict[str, int] = {
            name: base + i for i, name in enumerate(self._special_names)
        }
        self.inverse_special = {v: k for k, v in self.special_tokens.items()}
        self._special_re = (
            re.compile("(" + "|".join(re.escape(s) for s in self.special_tokens) + ")")
            if self.special_tokens
            else None
        )
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_id(self) -> int:
        return self.special_tokens["<|endoftext|>"]

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<|pad|>"]

    # --------------------------------------------------------------- training
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn merges from `text` until the vocabulary (incl. specials) reaches vocab_size."""
        num_merges = vocab_size - 256 - len(self._special_names)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(self._special_names)}")

        chunk_counts = Counter(self._compiled.findall(text))
        words: list[list[int]] = []
        freqs: list[int] = []
        for chunk, c in chunk_counts.items():
            words.append(list(chunk.encode("utf-8")))
            freqs.append(c)

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(wi)

        # Max-heap keyed by (count desc, pair asc). Entries go stale when counts
        # change; stale ones are skipped when popped (lazy deletion).
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: dict[tuple[int, int], int] = {}
        for k in range(num_merges):
            pair = None
            while heap:
                neg_c, p = heapq.heappop(heap)
                if pair_counts.get(p, 0) == -neg_c and -neg_c > 0:
                    pair = p
                    break
            if pair is None:
                if verbose:
                    print(f"no more pairs to merge after {k} merges")
                break
            new_id = 256 + k
            merges[pair] = new_id

            changed: set[tuple[int, int]] = set()
            for wi in list(where[pair]):
                w = words[wi]
                f = freqs[wi]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    where[p].discard(wi)
                    changed.add(p)
                nw = _merge_ids(w, pair, new_id)
                words[wi] = nw
                for p in zip(nw, nw[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                    changed.add(p)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c <= 0:
                    pair_counts.pop(p, None)
                    where.pop(p, None)
                else:
                    heapq.heappush(heap, (-c, p))

            if verbose and (k + 1) % 500 == 0:
                print(f"merge {k + 1}/{num_merges}: {pair} -> {new_id}")

        self.merges = merges
        self._rebuild()

    # --------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        merges = self.merges
        while len(ids) >= 2:
            best = None
            best_rank = None
            for p in zip(ids, ids[1:]):
                r = merges.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = p, r
            if best is None:
                break
            ids = _merge_ids(ids, best, best_rank)
        if len(self._cache) < _ENCODE_CACHE_MAX:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as ordinary text."""
        out: list[int] = []
        for chunk in self._compiled.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allowed_special: set[str] | str | None = None) -> list[int]:
        """Encode text. Special tokens are recognised only if listed in allowed_special
        (or allowed_special == "all"); otherwise they are encoded as plain text."""
        if allowed_special == "all":
            allowed = set(self.special_tokens)
        else:
            allowed = set(allowed_special or ())
        unknown = allowed - set(self.special_tokens)
        if unknown:
            raise ValueError(f"unknown special tokens: {unknown}")
        if not allowed:
            return self.encode_ordinary(text)
        pattern = re.compile("(" + "|".join(re.escape(s) for s in allowed) + ")")
        out: list[int] = []
        for part in pattern.split(text):
            if part in allowed:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        parts = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in self.inverse_special:
                parts.append(self.inverse_special[i].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id {i}")
        return b"".join(parts)

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_strings(self, ids: Iterable[int]) -> list[str]:
        """Per-token display strings (bytes decoded leniently), for visualisation."""
        return [self.decode_bytes([i]).decode("utf-8", errors="replace") for i in ids]

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        return {
            "version": FORMAT_VERSION,
            "pattern": self.pattern,
            "merges": [[a, b] for (a, b), _ in ordered],
            "special_tokens": dict(self.special_tokens),
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> BPETokenizer:
        if d.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer version {d.get('version')}")
        specials = sorted(d["special_tokens"].items(), key=lambda kv: kv[1])
        tok = cls(pattern=d["pattern"], special_tokens=[name for name, _ in specials])
        tok.merges = {(a, b): 256 + i for i, (a, b) in enumerate(d["merges"])}
        tok._rebuild()
        if tok.special_tokens != dict(d["special_tokens"]):
            raise ValueError("special token ids in file do not match merge count")
        return tok

    @classmethod
    def load(cls, path: str) -> BPETokenizer:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def hash(self) -> str:
        """Content hash stored in every checkpoint, so a model is never paired with the wrong vocab."""
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

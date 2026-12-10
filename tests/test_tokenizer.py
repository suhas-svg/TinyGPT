import random
from collections import Counter

import pytest
import regex as re
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tokenizer import BPETokenizer
from tokenizer.bpe import _merge_ids

SAMPLES = {
    "english": "Hello, world! It's a beautiful day, isn't it? We'll see.",
    "hindi": "नमस्ते दुनिया। हिन्दी भाषा बहुत सुंदर है।",
    "tamil": "வணக்கம் உலகம். தமிழ் ஒரு அழகான மொழி.",
    "emoji": "😀🚀🎉 👋🏽 👨‍👩‍👧‍👦 🇮🇳",
    "code": "def f(x):\n\tif x > 0:\n\t\treturn x ** 2  # square\n\treturn -1\r\n",
    "whitespace": "   leading\n\n\ntrailing   \t ",
    "empty": "",
    "special_as_text": "a <|endoftext|> b <|pad|>",
}


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_round_trip(tokenizer, name):
    s = SAMPLES[name]
    assert tokenizer.decode(tokenizer.encode(s)) == s


def test_round_trip_random_bytes(tokenizer):
    rng = random.Random(0)
    for _ in range(50):
        raw = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 200)))
        s = raw.decode("utf-8", errors="replace")
        assert tokenizer.decode(tokenizer.encode(s)) == s
        # Any byte sequence is representable at the byte level, too.
        assert tokenizer.decode_bytes(list(raw)) == raw


@settings(
    max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(st.text())
def test_round_trip_property(tokenizer, s):
    assert tokenizer.decode(tokenizer.encode(s)) == s


def test_training_compresses(tokenizer, corpus):
    ids = tokenizer.encode(corpus)
    assert len(corpus.encode("utf-8")) / len(ids) > 2.0
    assert tokenizer.vocab_size == 512


def test_devanagari_words_are_merged(tokenizer):
    # Combining marks are part of letter runs, so whole Hindi words become few tokens.
    word = "हिन्दी"
    assert len(tokenizer.encode(word)) < len(word.encode("utf-8")) / 2


def test_save_load_reencode(tokenizer, tmp_path, corpus):
    p = tmp_path / "tok.json"
    tokenizer.save(str(p))
    tok2 = BPETokenizer.load(str(p))
    assert tok2.encode(corpus) == tokenizer.encode(corpus)
    assert tok2.hash() == tokenizer.hash()
    assert tok2.special_tokens == tokenizer.special_tokens


def test_special_tokens(tokenizer):
    eot = tokenizer.eot_id
    ids = tokenizer.encode("hi<|endoftext|>there", allowed_special={"<|endoftext|>"})
    assert ids.count(eot) == 1
    assert eot not in tokenizer.encode("hi<|endoftext|>there")  # not allowed -> plain text
    assert tokenizer.decode(ids) == "hi<|endoftext|>there"
    assert tokenizer.pad_id == tokenizer.vocab_size - 1
    with pytest.raises(ValueError):
        tokenizer.encode("x", allowed_special={"<|nope|>"})


# ---------------------------------------------------------------------------
# Cross-check against a straightforward reference implementation that recounts
# every pair from scratch on each merge (no incremental bookkeeping, no heap).


def reference_train(text, vocab_size, pattern, n_special=2):
    chunks = Counter(re.findall(pattern, text))
    words = {tuple(c.encode("utf-8")): f for c, f in chunks.items()}
    merges = []
    for k in range(vocab_size - 256 - n_special):
        counts = Counter()
        for w, f in words.items():
            for p in zip(w, w[1:]):
                counts[p] += f
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        merges.append(best)
        new = {}
        for w, f in words.items():
            nw = tuple(_merge_ids(list(w), best, 256 + k))
            new[nw] = new.get(nw, 0) + f
        words = new
    return merges


def reference_encode(text, merges, pattern):
    ranks = {p: 256 + i for i, p in enumerate(merges)}
    out = []
    for chunk in re.findall(pattern, text):
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pairs = [p for p in zip(ids, ids[1:]) if p in ranks]
            if not pairs:
                break
            best = min(pairs, key=ranks.get)
            ids = _merge_ids(ids, best, ranks[best])
        out += ids
    return out


def test_matches_reference_implementation(corpus):
    text = corpus[:3000]
    tok = BPETokenizer()
    tok.train(text, vocab_size=256 + 2 + 120)
    ref = reference_train(text, 256 + 2 + 120, tok.pattern)
    ours = [p for p, _ in sorted(tok.merges.items(), key=lambda kv: kv[1])]
    assert ours == ref
    probe = "The lazy fox and Lily: नमस्ते 😀 print(add(1, 2))"
    assert tok.encode(probe) == reference_encode(probe, ref, tok.pattern)

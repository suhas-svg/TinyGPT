"""Validation loss, perplexity and bits per byte over a whole split (fixed windows).

    python -m eval.perplexity --ckpt runs/small/best.pt --data-dir data/tinystories
    python -m eval.perplexity --ckpt runs/small/best.pt --adapter runs/lora_r8/adapter.pt --data-dir data/domain
    python -m eval.perplexity --ckpt runs/ablation_rope/best.pt --data-dir data/tinystories --block-size 1024

Bits per byte is the headline metric: perplexity is not comparable across vocabularies.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from common import load_model, pick_device  # noqa: E402
from data.loader import iter_windows, load_meta  # noqa: E402
from eval.util import write_result  # noqa: E402


@torch.no_grad()
def evaluate(
    model, data_dir, split="val", block_size=None, batch_size=16, device="cpu", max_tokens=None
) -> dict:
    meta = load_meta(data_dir)
    block_size = block_size or model.cfg.block_size
    total_nll, total_tok = 0.0, 0
    for x, y in iter_windows(data_dir, split, block_size, batch_size, device, max_tokens):
        logits, _ = model(x)
        nll = torch.nn.functional.cross_entropy(
            logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum"
        )
        total_nll += nll.item()
        total_tok += y.numel()
    if total_tok == 0:
        raise ValueError("split is shorter than one window")
    loss = total_nll / total_tok
    tokens = meta[f"{split}_tokens"]
    nbytes = meta[f"{split}_bytes"]
    bpb = loss / math.log(2) * tokens / nbytes
    return {
        "split": split,
        "block_size": block_size,
        "tokens_evaluated": total_tok,
        "val_loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_byte": bpb,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--block-size", type=int, help="window length (RoPE length-extrapolation test)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", help="result JSON path (default results/perplexity_<run>.json)")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    model, tok, ckpt = load_model(args.ckpt, device, adapter_path=args.adapter)
    meta = load_meta(args.data_dir)
    if meta.get("tokenizer_hash") != tok.hash():
        raise SystemExit("dataset was tokenized with a different tokenizer than this model")
    t0 = time.time()
    res = evaluate(
        model, args.data_dir, args.split, args.block_size, args.batch_size, device, args.max_tokens
    )
    res.update(
        {
            "ckpt": args.ckpt,
            "adapter": args.adapter,
            "data_dir": args.data_dir,
            "seconds": round(time.time() - t0, 1),
        }
    )
    write_result(res, args.out, "perplexity", args.adapter or args.ckpt)


if __name__ == "__main__":
    main()

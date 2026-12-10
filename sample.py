"""Command-line generation.

python sample.py --ckpt runs/tiny/best.pt --prompt "ROMEO:" --max-new-tokens 200
python sample.py --ckpt runs/small/best.pt --adapter runs/lora_r8/adapter.pt --prompt "def "
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from common import load_model, pick_device


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--adapter", help="LoRA adapter.pt to apply on top of the checkpoint")
    ap.add_argument("--tokenizer")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    model, tok, _ = load_model(args.ckpt, device, args.tokenizer, args.adapter)
    torch.manual_seed(args.seed)
    ids = tok.encode(args.prompt, allowed_special="all") if args.prompt else [tok.eot_id]
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    for s in range(args.num_samples):
        idx = torch.tensor([ids], device=device)
        print(f"----- sample {s + 1} -----")
        print(args.prompt, end="", flush=True)
        t0 = time.perf_counter()
        pending: list[int] = []
        n = 0
        for nxt in model.generate_stream(
            idx,
            args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            use_cache=not args.no_cache,
            eos_id=tok.eot_id,
        ):
            t = nxt.item()
            n += 1
            if t == tok.eot_id:
                break
            pending.append(t)
            # Print only once the pending bytes form complete UTF-8 characters.
            raw = tok.decode_bytes(pending)
            try:
                print(raw.decode("utf-8"), end="", flush=True)
                pending = []
            except UnicodeDecodeError:
                if len(pending) > 8:
                    print(raw.decode("utf-8", errors="replace"), end="", flush=True)
                    pending = []
        dt = time.perf_counter() - t0
        print(f"\n[{n} tokens, {n / dt:.1f} tok/s]")


if __name__ == "__main__":
    main()

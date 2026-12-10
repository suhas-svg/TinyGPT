"""Sample gallery: 20 fixed prompts, 3 samples each at temperature 0.8, top-k 50.

    python -m eval.samples --ckpt runs/small/best.pt
    python -m eval.samples --ckpt runs/small/best.pt --adapter runs/lora_r8/adapter.pt \
        --prompts eval/prompts_domain.txt
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from common import load_model, pick_device  # noqa: E402
from eval.util import run_name, write_result  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--prompts", default=os.path.join(HERE, "prompts.txt"))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    model, tok, _ = load_model(args.ckpt, device, adapter_path=args.adapter)
    with open(args.prompts, encoding="utf-8") as f:
        prompts = [ln.rstrip("\n").replace("\\n", "\n") for ln in f if ln.strip()]
    gen = torch.Generator(device=device).manual_seed(args.seed)
    gallery = []
    for p in prompts:
        ids = tok.encode(p) or [tok.eot_id]
        outs = []
        for _ in range(args.n):
            out = model.generate(
                torch.tensor([ids], device=device),
                args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                eos_id=tok.eot_id,
                generator=gen,
            )
            new = [t for t in out[0, len(ids) :].tolist() if t != tok.eot_id]
            outs.append(tok.decode(new))
        gallery.append({"prompt": p, "samples": outs})

    name = run_name(args.adapter or args.ckpt)
    res = {
        "ckpt": args.ckpt,
        "adapter": args.adapter,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "gallery": gallery,
    }
    path = write_result(res, args.out, "samples", args.adapter or args.ckpt)
    md = os.path.splitext(path)[0] + ".md"
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# Samples: {name}\n\n")
        for g in gallery:
            f.write(f"## `{g['prompt'][:60]}`\n\n")
            for s in g["samples"]:
                f.write("> " + (g["prompt"] + s).replace("\n", "\n> ") + "\n\n")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()

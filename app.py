"""Gradio demo: streaming generation with model/adapter selection and a BPE tokenizer view.

python app.py --ckpt runs/small/best.pt --adapters runs        # finds runs/*/adapter.pt
"""

from __future__ import annotations

import argparse
import glob
import os
import time

import torch

from common import load_model, pick_device

COLORS = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fbcfe8", "#ddd6fe", "#fed7aa"]


def build_app(ckpt: str, adapter_dir: str | None, device: str):
    import gradio as gr

    adapters = {"base": None}
    if adapter_dir:
        for p in sorted(glob.glob(os.path.join(adapter_dir, "*", "adapter.pt"))):
            adapters[f"LoRA: {os.path.basename(os.path.dirname(p))}"] = p
    cache: dict[str, tuple] = {}

    def get(name: str):
        if name not in cache:
            cache[name] = load_model(ckpt, device, adapter_path=adapters[name])[:2]
        return cache[name]

    def generate(prompt, name, temperature, top_k, top_p, max_tokens):
        model, tok = get(name)
        ids = tok.encode(prompt) or [tok.eot_id]
        idx = torch.tensor([ids], device=device)
        out: list[int] = []
        t0 = time.perf_counter()
        for nxt in model.generate_stream(
            idx,
            int(max_tokens),
            temperature=float(temperature),
            top_k=int(top_k) or None,
            top_p=float(top_p) if top_p < 1 else None,
            eos_id=tok.eot_id,
        ):
            t = nxt.item()
            if t == tok.eot_id:
                break
            out.append(t)
            dt = time.perf_counter() - t0
            yield prompt + tok.decode(out), f"{len(out)} tokens · {len(out) / dt:.1f} tok/s"

    def tokenize(text, name):
        _, tok = get(name)
        ids = tok.encode(text)
        pieces = tok.token_strings(ids)
        spans = [(p, str(i % len(COLORS))) for i, p in enumerate(pieces)]
        nbytes = len(text.encode("utf-8"))
        info = f"{len(ids)} tokens · {nbytes} bytes · {nbytes / max(1, len(ids)):.2f} bytes/token"
        return spans, info, " ".join(map(str, ids))

    with gr.Blocks(title="TinyGPT") as demo:
        gr.Markdown("# TinyGPT\nA from-scratch GPT: byte-level BPE, KV-cache, RoPE, LoRA.")
        with gr.Tab("Generate"):
            with gr.Row():
                with gr.Column(scale=1):
                    model_sel = gr.Dropdown(list(adapters), value="base", label="Model")
                    temperature = gr.Slider(0.0, 2.0, 0.8, step=0.05, label="Temperature")
                    top_k = gr.Slider(0, 200, 50, step=1, label="Top-k (0 = off)")
                    top_p = gr.Slider(0.05, 1.0, 1.0, step=0.05, label="Top-p (1 = off)")
                    max_tokens = gr.Slider(16, 1024, 200, step=16, label="Max new tokens")
                with gr.Column(scale=2):
                    prompt = gr.Textbox("Once upon a time", label="Prompt", lines=3)
                    btn = gr.Button("Generate", variant="primary")
                    output = gr.Textbox(label="Output", lines=12)
                    speed = gr.Markdown()
            btn.click(
                generate,
                [prompt, model_sel, temperature, top_k, top_p, max_tokens],
                [output, speed],
            )
        with gr.Tab("Tokenizer"):
            text = gr.Textbox("Hello world! नमस्ते दुनिया 👋", label="Text", lines=3)
            tok_btn = gr.Button("Tokenize")
            spans = gr.HighlightedText(
                label="Tokens",
                show_legend=False,
                color_map={str(i): c for i, c in enumerate(COLORS)},
            )
            tok_info = gr.Markdown()
            tok_ids = gr.Textbox(label="Token ids")
            tok_btn.click(tokenize, [text, model_sel], [spans, tok_info, tok_ids])
    return demo


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=os.environ.get("TINYGPT_CKPT", "runs/small/best.pt"))
    ap.add_argument("--adapters", default="runs", help="directory searched for */adapter.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    demo = build_app(args.ckpt, args.adapters, pick_device(args.device))
    demo.queue().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

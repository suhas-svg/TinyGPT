# TinyGPT

A 5–30M parameter decoder-only language model built end to end in PyTorch. Everything is written from scratch: the byte-level BPE tokenizer, the transformer, KV-cache, RoPE, RMSNorm, SwiGLU and LoRA. No Hugging Face or tokenizer libraries are used. It trains on a single consumer GPU or Colab.

Status: the code is complete and tested (100 tests, ~30 s on CPU). The results tables below fill in as runs complete.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or /whl/cpu
pip install -r requirements.txt
pytest                                                   # all tests, CPU, < 60 s
```

The debugging protocol runs first: Tiny on TinyShakespeare.

```bash
python -m data.prepare --dataset shakespeare --vocab-size 4096   # downloads 1.1 MB
python train.py --config configs/tiny.yaml                       # step-0 loss should be ~ln(4096) = 8.32
python sample.py --ckpt runs/tiny/best.pt --prompt "ROMEO:"
```

Main pretraining run (Small, ~14M params, Colab T4):

```bash
python -m data.prepare --dataset tinystories --vocab-size 8192 --workers 8
python train.py --config configs/small.yaml --resume auto         # safe to re-run after a disconnect
python -m eval.perplexity --ckpt runs/small/best.pt --data-dir data/tinystories
```

On Colab, set `train.out_dir=/content/drive/MyDrive/tinygpt/small` so checkpoints survive disconnects. Any config value can be overridden the same way, e.g. `train.max_steps=100 model.n_layer=2`.

### Ablations

Five runs share the seed, data order and token budget. Only the model flags differ.

```bash
make ablation        # or run each configs/ablation_*.yaml through train.py, eval.perplexity, eval.benchmark
python -m eval.benchmark generate --ckpt runs/small/best.pt       # KV-cache: tokens/s at 128/512/1024
python -m eval.benchmark attn --config configs/small.yaml         # manual vs SDPA at T = 512/1024/2048
python -m eval.plots                                              # regenerates results/*.png and ablation.md
```

### LoRA fine-tuning

```bash
# the domain corpus must use the base model's tokenizer
python -m data.prepare --dataset text --input path/to/corpus --out data/domain \
    --tokenizer data/tinystories/tokenizer.json
python finetune_lora.py --config configs/lora_domain.yaml --base runs/small/best.pt
python finetune_lora.py --config configs/lora_domain.yaml --base runs/small/best.pt \
    lora.r=16 lora.alpha=32 train.out_dir=runs/lora_r16
python finetune_lora.py --config configs/lora_domain.yaml --base runs/small/best.pt --full \
    train.out_dir=runs/full_ft train.lr=1e-4                       # full fine-tuning reference
python sample.py --ckpt runs/small/best.pt --adapter runs/lora_r8/adapter.pt --prompt "..."
```

### Demo

```bash
python app.py --ckpt runs/small/best.pt --adapters runs     # Gradio; lists every runs/*/adapter.pt
```

The demo streams tokens with live tokens/s. It has controls for temperature, top-k, top-p and length, and a tokenizer view that colours each BPE token.

## Repository layout

```
tokenizer/   bpe.py (train/encode/decode/save/load), patterns.py (pre-split regex)
model/       config.py, attention.py (+ KVCache), rope.py, norms.py, mlp.py, block.py, gpt.py, lora.py
data/        prepare.py (tokenize once -> train.bin/val.bin/meta.json), loader.py (memmap windows)
configs/     tiny / small / medium, ablation_*, lora_domain
eval/        perplexity.py, benchmark.py, samples.py, tokenizer_stats.py, plots.py, prompts.txt
tests/       pytest + hypothesis
train.py  finetune_lora.py  sample.py  app.py  common.py  Makefile
```

## Model

| Config | n_layer | n_head | d_model | block | Params (V = 8192) |
| --- | --- | --- | --- | --- | --- |
| Tiny | 4 | 4 | 256 | 256 | 5.3M |
| Small | 6 | 6 | 384 | 512 | 14.0M |
| Medium | 8 | 8 | 512 | 1024 | 29.9M |

The baseline is a pre-norm GPT-2 decoder: learned positions, LayerNorm without bias, a GELU MLP, no Linear biases, and a tied `lm_head`. Residual projections are initialised with std 0.02/√(2·n_layer). Each upgrade is a config flag, so all of them can be ablated in the same code:

| Flag | Values |
| --- | --- |
| `pos_encoding` | `learned`, `rope` |
| `norm` | `layernorm`, `rmsnorm` |
| `mlp` | `gelu`, `swiglu` |
| `attn_impl` | `manual`, `sdpa` |

KV-cache is used at inference via `generate(..., use_cache=True)`.

## Results

Fill in from `results/` after the runs complete (`python -m eval.plots` regenerates everything).

| Run | Val loss | Perplexity | Bits/byte | Train tok/s | Peak mem |
| --- | --- | --- | --- | --- | --- |
| baseline | | | | | |
| +RoPE | | | | | |
| +RMSNorm/SwiGLU | | | | | |
| +fused attention | | | | | |
| all | | | | | |

Bits per byte is the headline metric, because perplexity is not comparable across vocabulary sizes.

## Design notes and deviations from the spec

- **Pre-split regex.** The GPT-4 pattern is used, with one change: combining marks (`\p{M}`) count as letters. Devanagari and Tamil vowel signs are combining marks. Without this, Hindi words are cut into many tiny chunks that BPE can never merge.
- **SwiGLU hidden size.** The hidden size is 8d/3 rounded to a multiple of 64. That matches the GELU MLP's parameter count exactly for Small (d = 384), and to within about 3% for Tiny and Medium.
- **Generation past `block_size`.** With the KV-cache, the context slides: when the cache is full, it is re-prefilled with the most recent half-window. The cached and uncached paths are identical inside one window (tested over 64 steps).
- **Small config schedule.** The spec's floor of 200 warmup steps and 1,000-step checkpoint interval assume long runs. The 600-step Small run (~315M tokens) uses 30 warmup steps and checkpoints every 50 steps.
- **`torch.compile`** is off by default because it needs Triton, which is unavailable on Windows. Turn it on with `train.compile=true` on Linux or Colab.
- **Exact resume.** Checkpoints store the model, optimizer, GradScaler, step, RNG states (Python, NumPy, torch, CUDA) and the data sampler's generator. Every checkpoint also stores the tokenizer hash, and loading refuses a mismatched tokenizer.
- **Logging.** Metrics always go to `runs/<name>/metrics.csv`. TensorBoard and W&B are optional (`train.tensorboard=true`, `train.wandb=true`).

## Hardware notes

Tiny trains on CPU at about 5k tokens/s (measured with block size 128 on a desktop CPU). A 2 GB GPU such as a GTX 1050 should fit Tiny, and Small with a small micro-batch (`train.batch_size=4 train.grad_accum=256`). This is untested. It has no tensor cores or bf16, so use `train.dtype=fp32`, and check that your PyTorch CUDA build still supports its architecture (sm_61). For the Small and Medium runs, Colab (T4 or A100) is the intended target.

PY ?= python
CONFIG ?= tiny

.PHONY: test lint format data-shakespeare data-tinystories train eval ablation demo plots

test:
	$(PY) -m pytest

lint:
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check . --fix

data-shakespeare:
	$(PY) -m data.prepare --dataset shakespeare --vocab-size 4096

data-tinystories:
	$(PY) -m data.prepare --dataset tinystories --vocab-size 8192

train:
	$(PY) train.py --config configs/$(CONFIG).yaml --resume auto

eval:
	$(PY) -m eval.perplexity --ckpt runs/$(CONFIG)/best.pt --data-dir data/tinystories
	$(PY) -m eval.benchmark generate --ckpt runs/$(CONFIG)/best.pt
	$(PY) -m eval.samples --ckpt runs/$(CONFIG)/best.pt
	$(PY) -m eval.plots

ablation:
	for run in baseline rope rmsnorm_swiglu sdpa all; do \
		$(PY) train.py --config configs/ablation_$$run.yaml --resume auto && \
		$(PY) -m eval.perplexity --ckpt runs/ablation_$$run/best.pt --data-dir data/tinystories && \
		$(PY) -m eval.benchmark train --config configs/ablation_$$run.yaml || exit 1; \
	done
	$(PY) -m eval.plots

plots:
	$(PY) -m eval.plots

demo:
	$(PY) app.py --ckpt runs/$(CONFIG)/best.pt

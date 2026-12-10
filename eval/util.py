from __future__ import annotations

import json
import os


def run_name(path: str) -> str:
    """runs/small/best.pt -> small"""
    stem, ext = os.path.splitext(os.path.basename(path))
    if ext in (".yaml", ".yml"):
        return stem
    parts = os.path.normpath(path).split(os.sep)
    return parts[-2] if len(parts) >= 2 else os.path.splitext(parts[-1])[0]


def write_result(res: dict, out: str | None, kind: str, source: str) -> str:
    out = out or os.path.join("results", f"{kind}_{run_name(source)}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"wrote {out}")
    return out

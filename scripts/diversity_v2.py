"""Diversity metrics, data v1.1 train vs data v2 train (DATA_V2.md section "Diversity vs v1").

  python scripts/diversity_v2.py [--tiny-model] [--out data/pg_rls_migrations_v2/diversity_metrics.json]

--tiny-model (needs torch): a 1-layer char GRU (128 units) is trained for a fixed budget on reference patches of
343 train tasks of each dataset and scored on held-out test references; lower held-out bits/char and a smaller
train/held-out gap mean the answers are more templated (easier to memorize). CPU, ~2-4 min per dataset.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tasks.gen_v2 import metrics as M  # noqa: E402


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def tiny_model(train_txt: list[str], test_txt: list[str], steps: int = 600, seed: int = 0) -> dict:
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    vocab = sorted({c for s in train_txt + test_txt for c in s})
    idx = {c: i for i, c in enumerate(vocab)}
    tr = torch.tensor([idx[c] for c in "\x00".join(train_txt) if c in idx])
    te = torch.tensor([idx[c] for c in "\x00".join(test_txt) if c in idx])

    class LM(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.e = torch.nn.Embedding(v, 48)
            self.r = torch.nn.GRU(48, 128, batch_first=True)
            self.o = torch.nn.Linear(128, v)

        def forward(self, x):
            return self.o(self.r(self.e(x))[0])

    m = LM(len(vocab))
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    L, B = 128, 32
    rng = random.Random(seed)
    for _ in range(steps):
        st = [rng.randrange(0, len(tr) - L - 1) for _ in range(B)]
        x = torch.stack([tr[s:s + L] for s in st])
        y = torch.stack([tr[s + 1:s + L + 1] for s in st])
        loss = torch.nn.functional.cross_entropy(m(x).reshape(-1, len(vocab)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    def bpc(seq):
        m.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, min(len(seq), 40000) - L - 1, L):
                x, y = seq[s:s + L][None], seq[s + 1:s + L + 1][None]
                tot += torch.nn.functional.cross_entropy(m(x)[0], y[0], reduction="sum").item()
                n += L
        m.train()
        return tot / n / math.log(2)
    a, b = bpc(tr), bpc(te)
    return {"train_bpc": round(a, 3), "heldout_bpc": round(b, 3), "gap": round(b - a, 3), "steps": steps,
            "train_chars": len(tr)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=os.path.join(ROOT, "data", "pg_rls_migrations_v1.1"))
    ap.add_argument("--v2", default=os.path.join(ROOT, "data", "pg_rls_migrations_v2"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "pg_rls_migrations_v2", "diversity_metrics.json"))
    ap.add_argument("--tiny-model", action="store_true")
    a = ap.parse_args()
    v1_train, v1_test = load(os.path.join(a.v1, "train.jsonl")), load(os.path.join(a.v1, "test.jsonl"))
    v2_train, v2_test = load(os.path.join(a.v2, "train.jsonl")), load(os.path.join(a.v2, "test.jsonl"))
    n_eq = len(v1_train)
    rep = {"equal_sample_size": n_eq}
    for name, tr, te in (("v1.1", v1_train, v1_test), ("v2", v2_train, v2_test)):
        t0 = time.time()
        rep[name] = M.full_report(tr, te, n_eq)
        print(f"{name}: metrics in {time.time() - t0:.0f}s", flush=True)
    if a.tiny_model:
        try:
            import torch  # noqa: F401
            for name, tr, te in (("v1.1", v1_train, v1_test), ("v2", v2_train, v2_test)):
                sub = M.sample(tr, n_eq, 0)
                t0 = time.time()
                rep[name]["tiny_model"] = tiny_model([t["reference_patch"] for t in sub],
                                                     [t["reference_patch"] for t in te])
                print(f"{name}: tiny model {rep[name]['tiny_model']} in {time.time() - t0:.0f}s", flush=True)
        except ImportError:
            rep["tiny_model"] = "skipped: torch not installed"
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: rep[k] for k in ("v1.1", "v2")}, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())

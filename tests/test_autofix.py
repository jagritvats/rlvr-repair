"""Thinking-on truncation autofix in passk_gen.run_jobs (dry mode, no GPU, no verifier).

NEWMODEL_DRY_TRUNC selects the fake-sample truncation pattern (see passk_gen._fake_samples):
  unset   -> pilot below threshold, cap stays 4096, no lower bound
  fixable -> pilot truncated at 4096, autofix to 8192 / k 2, row fine afterwards
  always  -> autofix applied but the row stays truncated -> lower_bound True (TRUNCATION-BOUND)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from passk_gen import _fake_samples, trunc_stats  # noqa: E402

OOD = "data/pg_rls_migrations_ood/ood.jsonl"
AF = {"pilot_tasks": 12, "threshold": 0.30, "max_new_fix": 8192, "k_fix": 2, "pilot_est_min": 2.0,
      "est_scale_kfix": 1.3}


def _task():
    return json.loads(open(os.path.join(HERE, OOD), encoding="utf-8").readline())


def test_trunc_stats_counts_length_and_unclosed():
    ss = [{"raw": "r</think>\n\nA", "finish_reason": "stop", "gen_tokens": 10},
          {"raw": "never closed", "finish_reason": "length", "gen_tokens": 4096},
          {"raw": "closed late</think>x", "finish_reason": "length", "gen_tokens": 4096},
          {"raw": "unclosed but stopped", "finish_reason": "stop", "gen_tokens": 50}]
    st = trunc_stats(ss, True)
    assert (st["n"], st["length"], st["unclosed"], st["union"]) == (4, 2, 2, 3)
    assert st["trunc_rate"] == 0.75
    off = trunc_stats([{"text": "x", "finish_reason": "stop", "gen_tokens": 3}], False)
    assert off["unclosed"] == 0 and off["trunc_rate"] == 0.0


@pytest.mark.parametrize("mode,cap,lo,hi", [("", 4096, 0.0, 0.3), ("fixable", 4096, 0.7, 0.9),
                                             ("fixable", 8192, 0.0, 0.3), ("always", 8192, 0.7, 0.9)])
def test_fake_sample_modes(monkeypatch, mode, cap, lo, hi):
    monkeypatch.setenv("NEWMODEL_DRY_TRUNC", mode)
    t = _task()
    ss = [x for i in range(40) for x in _fake_samples(t, 1, True, salt=i, max_new=cap)]
    assert lo <= trunc_stats(ss, True)["trunc_rate"] <= hi


def _run(tmp_path, mode):
    jobs = [{"label": "m-off-ood", "tasks": OOD, "thinking": False, "k": 2, "max_new": 512, "passes": 1,
             "est_min": 0},
            {"label": "m-on-ood", "tasks": OOD, "thinking": True, "k": 4, "max_new": 4096, "passes": 2,
             "est_min": 0, "autofix": AF}]
    jp = tmp_path / "jobs.json"
    jp.write_text(json.dumps(jobs))
    env = dict(os.environ, NEWMODEL_DRY_TRUNC=mode, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "passk_gen.py", "--model", "dry", "--jobs", str(jp), "--out",
                        str(tmp_path), "--max-model-len", "10240", "--dry"], cwd=HERE, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.load(open(tmp_path / "m-on-ood.gen.done"))
    off = json.load(open(tmp_path / "m-off-ood.gen.done"))
    return r.stdout, meta, off


def test_no_autofix_when_pilot_clean(tmp_path):
    out, meta, off = _run(tmp_path, "")
    assert "TRUNC ['m-on-ood'] PILOT" in out and "AUTOFIX ['m-on-ood']: not needed" in out
    assert meta["max_new_tokens"] == 4096 and meta["k_done"] == 4 and not meta["lower_bound"]
    assert meta["autofix"]["status"].startswith("not needed")
    assert off["autofix"]["status"].startswith("not applicable") and "PILOT ['m-off" not in out
    assert out.count("[gen] TRUNC ['m-on-ood'] pass") == 2 and "[gen] TRUNC ['m-off-ood'] pass 1/1" in out


def test_autofix_applied_and_fixed(tmp_path):
    out, meta, _ = _run(tmp_path, "fixable")
    assert "AUTOFIX ['m-on-ood']: pilot" in out and "cap -> 8192, k 4 -> 2" in out
    assert meta["max_new_tokens"] == 8192 and meta["k_done"] == 2 and meta["max_new_tokens_planned"] == 4096
    assert meta["autofix"]["status"].startswith("APPLIED") and not meta["lower_bound"]
    assert "TRUNCATION-BOUND" not in out
    assert meta["trunc"]["trunc_rate"] <= 0.30


def test_truncation_bound_flagged(tmp_path):
    out, meta, _ = _run(tmp_path, "always")
    assert meta["autofix"]["status"].startswith("APPLIED") and meta["max_new_tokens"] == 8192
    assert "TRUNCATION-BOUND m-on-ood" in out and meta["lower_bound"]
    assert "cap 8192" in meta["lower_bound_reason"]


def test_no_room_for_bigger_cap_is_lower_bound(tmp_path):
    jobs = [{"label": "m-on-ood", "tasks": OOD, "thinking": True, "k": 4, "max_new": 4096, "passes": 1,
             "est_min": 0, "autofix": AF}]
    jp = tmp_path / "jobs.json"
    jp.write_text(json.dumps(jobs))
    env = dict(os.environ, NEWMODEL_DRY_TRUNC="fixable", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "passk_gen.py", "--model", "dry", "--jobs", str(jp), "--out",
                        str(tmp_path), "--max-model-len", "6144", "--dry"], cwd=HERE, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.load(open(tmp_path / "m-on-ood.gen.done"))
    assert meta["max_new_tokens"] == 4096 and meta["lower_bound"]
    assert "needed but max_model_len 6144" in meta["autofix"]["status"]

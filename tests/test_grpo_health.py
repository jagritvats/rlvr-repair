"""Unit tests for diagnostics.grpo_health (no GPU, no DB required)."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diagnostics.grpo_health import (  # noqa: E402
    GRPOHealthCallback,
    GRPOHealthMonitor,
    HealthConfig,
    analyze_grpo_log,
    check_merge_shift,
    main,
)


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_healthy_run_passes():
    records = [
        {"step": 5, "reward": 0.40, "frac_reward_zero_std": 0.25, "kl": 0.12, "safe_false_refusal": 0.04, "json_valid_rate": 1.0},
        {"step": 10, "reward": 0.55, "frac_reward_zero_std": 0.30, "kl": 0.18, "safe_false_refusal": 0.04, "json_valid_rate": 1.0},
        {"step": 15, "reward": 0.68, "frac_reward_zero_std": 0.20, "kl": 0.22, "safe_false_refusal": 0.03, "json_valid_rate": 0.99},
        {"step": 15, "train_runtime": 120.0, "train_loss": 0.05},  # TRL summary row ignored
    ]
    report = GRPOHealthMonitor().analyze_records(records)
    assert report.ok
    assert report.steps_analyzed == 3
    assert report.alerts == []
    assert report.max_zero_std_streak == 0
    assert report.max_kl == pytest.approx(0.22)
    assert report.reward_delta == pytest.approx(0.28)
    assert report.min_format_valid == pytest.approx(0.99)


def test_zero_variance_collapse_after_patience(tmp_path):
    log_path = tmp_path / "grpo_log_history.json"
    rows = [
        {"step": 5, "reward": 1.65, "reward_std": 0.0, "frac_reward_zero_std": 1.0, "kl": 0.91},
        {"step": 10, "reward": 1.85, "reward_std": 0.0, "frac_reward_zero_std": 1.0, "kl": 0.75},
        {"step": 15, "reward": 1.70, "reward_std": 0.0, "frac_reward_zero_std": 1.0, "kl": 0.80},
        {"step": 20, "reward": 1.75, "reward_std": 0.0, "frac_reward_zero_std": 1.0, "kl": 0.96},
        {"step": 20, "train_runtime": 2756.6, "train_loss": 0.0336},
    ]
    log_path.write_text(json.dumps(rows), encoding="utf-8")

    report = analyze_grpo_log(log_path, config=HealthConfig(zero_std_threshold=0.85, zero_std_patience=3))
    assert not report.ok
    assert report.has_code("zero_variance_collapse")
    assert report.max_zero_std_streak == 4
    assert report.mean_frac_reward_zero_std == pytest.approx(1.0)
    # Emits once per unbroken collapse streak rather than spamming every step
    z_alerts = [a for a in report.alerts if a.code == "zero_variance_collapse"]
    assert len(z_alerts) == 1
    assert z_alerts[0].step == 15


def test_zero_variance_broken_streak_does_not_alert():
    records = [
        {"step": 1, "frac_reward_zero_std": 0.90},
        {"step": 2, "frac_reward_zero_std": 0.95},
        {"step": 3, "frac_reward_zero_std": 0.50},
        {"step": 4, "frac_reward_zero_std": 0.90},
        {"step": 5, "frac_reward_zero_std": 0.90},
    ]
    report = GRPOHealthMonitor(HealthConfig(zero_std_patience=3)).analyze_records(records)
    assert report.ok
    assert report.max_zero_std_streak == 2


def test_zero_variance_inferred_from_reward_std_jsonl(tmp_path):
    log_path = tmp_path / "metrics.jsonl"
    _write_jsonl(
        log_path,
        [
            {"step": 1, "rewards/main/mean": 1.5, "rewards/main/std": 0.0},
            {"step": 2, "rewards/main/mean": 1.6, "rewards/main/std": 0.0},
            {"step": 3, "rewards/main/mean": 1.5, "rewards/main/std": 0.0},
        ],
    )
    report = analyze_grpo_log(log_path)
    assert not report.ok
    assert report.has_code("zero_variance_collapse")


def test_kl_divergence_spike_and_alias():
    records = [
        {"step": 10, "objective/kl": 0.6},
        {"step": 20, "objective/kl": 1.94},
    ]
    report = GRPOHealthMonitor(HealthConfig(kl_threshold=1.5)).analyze_records(records)
    assert not report.ok
    assert report.has_code("kl_divergence_spike")
    assert report.max_kl == pytest.approx(1.94)


def test_reward_hacking_oversmash_and_false_refusal_drift():
    records = [
        {"step": 10, "reward": 0.50, "safe_false_refusal": 0.02, "oversmash_rate": 0.01},
        {"step": 20, "reward": 0.65, "safe_false_refusal": 0.16, "oversmash_rate": 0.01},
    ]
    report = GRPOHealthMonitor().analyze_records(records)
    assert not report.ok
    assert report.has_code("reward_hacking_drift")
    assert report.alerts[0].metric == "safe_false_refusal"


def test_hack_rate_and_format_collapse_alerts():
    records = [
        {"step": 5, "reward": 0.5, "hack_rate": 0.01, "json_valid_rate": 1.0},
        {"step": 10, "reward": 0.5, "hack_rate": 0.12, "json_valid_rate": 0.88},
    ]
    report = GRPOHealthMonitor().analyze_records(records)
    assert not report.ok
    assert report.has_code("reward_hacking_drift")
    assert report.has_code("format_collapse")


def test_callback_stops_training_on_critical():
    fired = []
    cb = GRPOHealthCallback(
        config=HealthConfig(kl_threshold=1.0, stop_on_critical=True),
        on_alert=fired.append,
    )
    control = SimpleNamespace(should_training_stop=False)
    cb.on_log(None, SimpleNamespace(global_step=1), control, logs={"kl": 0.5})
    assert not control.should_training_stop
    assert fired == []

    cb.on_log(None, SimpleNamespace(global_step=2), control, logs={"kl": 1.8})
    assert control.should_training_stop is True
    assert len(fired) == 1
    assert fired[0].code == "kl_divergence_spike"


def test_merge_shift_passes_on_exact_match(tmp_path):
    before = tmp_path / "nf4.jsonl"
    after = tmp_path / "bf16.jsonl"
    rows = [
        {"row_id": f"r{i}", "gt_label": "HIGH", "pred_raw_argmax": "HIGH", "logits": [1.0, 2.0, 5.0]}
        for i in range(25)
    ]
    _write_jsonl(before, rows)
    _write_jsonl(after, rows)

    rep = check_merge_shift(before, after, max_logit_delta=0.1)
    assert rep.passed
    assert rep.n_compared == 25
    assert rep.exact_agreement == pytest.approx(1.0)
    assert rep.accuracy_delta == pytest.approx(0.0)
    assert rep.max_logit_diff == pytest.approx(0.0)


def test_merge_shift_flags_4pt_accuracy_drop(tmp_path):
    before = tmp_path / "nf4.jsonl"
    after = tmp_path / "bf16.jsonl"
    # 12/25 = 48.0% before -> 11/25 = 44.0% after (-4.0 pt shift, 1 item flipped)
    b_rows = [
        {"id": f"img_{i:02d}", "gt_label": 1, "pred": 1 if i < 12 else 0, "score": 1.0 if i < 12 else 0.0}
        for i in range(25)
    ]
    a_rows = [
        {"id": f"img_{i:02d}", "gt_label": 1, "pred": 1 if i < 11 else 0, "score": 1.0 if i < 11 else 0.0}
        for i in range(25)
    ]
    _write_jsonl(before, b_rows)
    _write_jsonl(after, a_rows)

    rep = check_merge_shift(before, after, max_metric_drop=0.02, max_disagreement=0.02)
    assert not rep.passed
    assert rep.alert is not None
    assert rep.alert.code == "merge_shift_detected"
    assert rep.changed_ids == ["img_11"]
    assert rep.accuracy_before == pytest.approx(0.48)
    assert rep.accuracy_after == pytest.approx(0.44)
    assert rep.accuracy_delta == pytest.approx(-0.04)


def test_merge_shift_flags_logit_drift_and_span_counts(tmp_path):
    before = tmp_path / "before.jsonl"
    after = tmp_path / "after.jsonl"
    _write_jsonl(
        before,
        [
            {"id": "s1", "spans": [{"label": "private_person", "bbox": [1, 2, 3, 4]}, {"label": "secret", "bbox": [5, 6, 7, 8]}], "logits": [2.0, 4.0]},
            {"id": "s2", "spans": [{"label": "private_email", "bbox": [1, 1, 2, 2]}], "logits": [3.0, 1.0]},
        ],
    )
    _write_jsonl(
        after,
        [
            {"id": "s1", "spans": [{"label": "private_person", "bbox": [1, 2, 3, 4]}], "logits": [2.0, 3.1]},
            {"id": "s2", "spans": [{"label": "private_email", "bbox": [1, 1, 2, 2]}], "logits": [3.0, 1.0]},
        ],
    )
    rep = check_merge_shift(before, after, max_disagreement=0.10, max_logit_delta=0.5)
    assert not rep.passed
    assert rep.span_count_before == 3
    assert rep.span_count_after == 2
    assert rep.span_count_delta == -1
    assert rep.max_logit_diff == pytest.approx(0.9)
    assert rep.changed_ids == ["s1"]


def test_cli_exit_codes(tmp_path):
    healthy = tmp_path / "ok.jsonl"
    bad = tmp_path / "bad.jsonl"
    _write_jsonl(healthy, [{"step": 1, "frac_reward_zero_std": 0.2, "kl": 0.1}])
    _write_jsonl(bad, [{"step": 1, "kl": 2.5}])

    assert main(["analyze", str(healthy)]) == 0
    assert main(["analyze", str(bad)]) == 1

    p1 = tmp_path / "p1.jsonl"
    p2 = tmp_path / "p2.jsonl"
    _write_jsonl(p1, [{"id": "a", "pred": "SAFE"}, {"id": "b", "pred": "HIGH"}])
    _write_jsonl(p2, [{"id": "a", "pred": "SAFE"}, {"id": "b", "pred": "LOW"}])
    assert main(["merge-shift", str(p1), str(p1)]) == 0
    assert main(["merge-shift", str(p1), str(p2)]) == 1

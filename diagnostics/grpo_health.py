"""Lightweight GRPO/RLVR training health monitor and QLoRA merge-shift checker.

Works in three ways with zero required third-party dependencies:
1. Standalone analyzer on TRL/Unsloth JSON (`grpo_log_history.json`) or JSONL (`metrics.jsonl`) logs.
2. Drop-in `transformers.TrainerCallback` via `GRPOHealthCallback` or `monitor.as_trainer_callback()`.
3. Post-merge regression check comparing pre-merge NF4+LoRA vs post-merge BF16/GGUF JSONL predictions.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

_KL_KEYS = ("kl", "objective/kl", "policy/kl")
_REWARD_KEYS = ("reward", "train/reward", "rewards/mean")
_NEG_FP_KEYS = (
    "false_refusal_rate",
    "safe_false_refusal",
    "oversmash_rate",
    "clean_neg_oversmash",
    "hard_neg_frr",
    "neg_fp_rate",
)
_HACK_KEYS = ("hack_rate", "reward_hack_rate")
_FORMAT_KEYS = ("json_valid_rate", "format_valid_rate", "schema_valid_rate", "json_pass_rate")

_DEFAULT_ID_KEYS = ("id", "row_id", "episode_id", "task_id")
_DEFAULT_PRED_KEYS = (
    "predicted_verdict",
    "pred",
    "pred_raw_argmax",
    "pred_greedy_gen",
    "strict_pass",
    "prediction",
    "completion",
)
_DEFAULT_LABEL_KEYS = ("gt_label", "expected_verdict", "gold_label", "target", "label")
_DEFAULT_SCORE_KEYS = ("reward", "score", "region_zero_leak", "strict_pass")
_DEFAULT_LOGIT_KEYS = ("logits", "probs_raw", "probs")


@dataclass(frozen=True)
class HealthAlert:
    code: str
    severity: str
    step: int | None
    metric: str
    value: float
    threshold: float
    message: str
    hint: str


@dataclass
class HealthConfig:
    zero_std_threshold: float = 0.85
    zero_std_patience: int = 3
    kl_threshold: float = 1.5
    reward_gain_min: float = 0.05
    neg_fp_drift_threshold: float = 0.05
    neg_fp_max: float = 0.10
    hack_rate_threshold: float = 0.05
    min_format_valid: float = 0.95
    stop_on_critical: bool = False


@dataclass
class HealthReport:
    steps_analyzed: int
    alerts: list[HealthAlert] = field(default_factory=list)
    max_zero_std_streak: int = 0
    mean_frac_reward_zero_std: float | None = None
    max_kl: float | None = None
    reward_delta: float | None = None
    min_format_valid: float | None = None

    @property
    def ok(self) -> bool:
        return not any(a.severity == "critical" for a in self.alerts)

    def has_code(self, code: str) -> bool:
        return any(a.code == code for a in self.alerts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "steps_analyzed": self.steps_analyzed,
            "max_zero_std_streak": self.max_zero_std_streak,
            "mean_frac_reward_zero_std": self.mean_frac_reward_zero_std,
            "max_kl": self.max_kl,
            "reward_delta": self.reward_delta,
            "min_format_valid": self.min_format_valid,
            "alerts": [asdict(a) for a in self.alerts],
        }


@dataclass
class MergeShiftReport:
    n_compared: int
    missing_in_before: int
    missing_in_after: int
    exact_agreement: float
    disagreement_rate: float
    changed_ids: list[str]
    accuracy_before: float | None = None
    accuracy_after: float | None = None
    accuracy_delta: float | None = None
    mean_score_before: float | None = None
    mean_score_after: float | None = None
    mean_score_delta: float | None = None
    mean_max_logit_diff: float | None = None
    max_logit_diff: float | None = None
    span_count_before: int | None = None
    span_count_after: int | None = None
    span_count_delta: int | None = None
    alert: HealthAlert | None = None

    @property
    def passed(self) -> bool:
        return self.alert is None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["passed"] = self.passed
        return data


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and not math.isnan(value) and not math.isinf(value):
        return float(value)
    return None


def _first_float(metrics: Mapping[str, Any], keys: Sequence[str]) -> tuple[str | None, float | None]:
    for key in keys:
        if key in metrics:
            val = _as_float(metrics[key])
            if val is not None:
                return key, val
    return None, None


def _extract_reward(metrics: Mapping[str, Any]) -> tuple[str | None, float | None]:
    key, val = _first_float(metrics, _REWARD_KEYS)
    if val is not None:
        return key, val
    for k, v in metrics.items():
        if k.startswith("rewards/") and k.endswith("/mean"):
            fv = _as_float(v)
            if fv is not None:
                return k, fv
    return None, None


def _extract_zero_std(metrics: Mapping[str, Any]) -> tuple[str | None, float | None]:
    if "frac_reward_zero_std" in metrics:
        fv = _as_float(metrics["frac_reward_zero_std"])
        if fv is not None:
            return "frac_reward_zero_std", fv
    if "reward_std" in metrics:
        fv = _as_float(metrics["reward_std"])
        if fv is not None:
            return "reward_std", 1.0 if fv <= 1e-8 else 0.0
    for k, v in metrics.items():
        if k.startswith("rewards/") and k.endswith("/std"):
            fv = _as_float(v)
            if fv is not None:
                return k, 1.0 if fv <= 1e-8 else 0.0
    return None, None


def _is_step_record(metrics: Mapping[str, Any]) -> bool:
    if _extract_zero_std(metrics)[1] is not None:
        return True
    if _first_float(metrics, _KL_KEYS)[1] is not None:
        return True
    if _extract_reward(metrics)[1] is not None:
        return True
    if _first_float(metrics, _NEG_FP_KEYS)[1] is not None:
        return True
    if _first_float(metrics, _HACK_KEYS)[1] is not None:
        return True
    if _first_float(metrics, _FORMAT_KEYS)[1] is not None:
        return True
    return False


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load either a JSON list (TRL log_history) or line-delimited JSONL."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return [row for row in data if isinstance(row, dict)]
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object on line {lineno} of {path}")
        records.append(row)
    return records


class GRPOHealthMonitor:
    """Tracks GRPO/RLVR step logs and flags variance collapse, KL spikes, and reward hacking."""

    def __init__(
        self,
        config: HealthConfig | None = None,
        on_alert: Callable[[HealthAlert], None] | None = None,
    ) -> None:
        self.config = config or HealthConfig()
        self.on_alert = on_alert
        self.reset()

    def reset(self) -> None:
        self._steps: int = 0
        self._alerts: list[HealthAlert] = []
        self._zero_std_streak: int = 0
        self._zero_std_alerted_in_streak: bool = False
        self._max_zero_std_streak: int = 0
        self._zero_std_values: list[float] = []
        self._max_kl: float | None = None
        self._baseline_reward: float | None = None
        self._last_reward: float | None = None
        self._baseline_neg_fp: dict[str, float] = {}
        self._min_format_valid: float | None = None

    def _emit(self, alert: HealthAlert, step_alerts: list[HealthAlert]) -> None:
        self._alerts.append(alert)
        step_alerts.append(alert)
        if self.on_alert is not None:
            self.on_alert(alert)

    def update(self, step: int | None, metrics: Mapping[str, Any]) -> list[HealthAlert]:
        """Ingest one logged step and return any alerts triggered on this step."""
        if not _is_step_record(metrics):
            return []

        cfg = self.config
        self._steps += 1
        step_alerts: list[HealthAlert] = []

        # 1. Zero-variance collapse (dead GRPO advantage / SFT saturation)
        z_key, z_val = _extract_zero_std(metrics)
        if z_val is not None:
            self._zero_std_values.append(z_val)
            if z_val >= cfg.zero_std_threshold:
                self._zero_std_streak += 1
                if self._zero_std_streak > self._max_zero_std_streak:
                    self._max_zero_std_streak = self._zero_std_streak
                if (
                    self._zero_std_streak >= cfg.zero_std_patience
                    and not self._zero_std_alerted_in_streak
                ):
                    self._zero_std_alerted_in_streak = True
                    self._emit(
                        HealthAlert(
                            code="zero_variance_collapse",
                            severity="critical",
                            step=step,
                            metric=z_key or "frac_reward_zero_std",
                            value=z_val,
                            threshold=cfg.zero_std_threshold,
                            message=(
                                f"GRPO reward variance collapsed ({z_key}={z_val:.3f} >= "
                                f"{cfg.zero_std_threshold:.2f} for {self._zero_std_streak} consecutive steps)."
                            ),
                            hint=(
                                "Stop GRPO: group advantages are zero and KL regularization alone will drift weights. "
                                "Cut SFT epochs, increase rollout diversity/temperature, or add harder prompts."
                            ),
                        ),
                        step_alerts,
                    )
            else:
                self._zero_std_streak = 0
                self._zero_std_alerted_in_streak = False

        # 2. KL divergence spike / policy drift
        kl_key, kl_val = _first_float(metrics, _KL_KEYS)
        if kl_val is not None:
            if self._max_kl is None or kl_val > self._max_kl:
                self._max_kl = kl_val
            if kl_val > cfg.kl_threshold:
                self._emit(
                    HealthAlert(
                        code="kl_divergence_spike",
                        severity="critical",
                        step=step,
                        metric=kl_key or "kl",
                        value=kl_val,
                        threshold=cfg.kl_threshold,
                        message=f"Policy KL divergence spiked ({kl_key}={kl_val:.4f} > {cfg.kl_threshold:.4f}).",
                        hint="Lower learning rate, raise beta, or verify reference model / adapter anchoring.",
                    ),
                    step_alerts,
                )

        # 3a. Reward-hacking / oversmash / false-refusal drift
        _, rew_val = _extract_reward(metrics)
        if rew_val is not None:
            if self._baseline_reward is None:
                self._baseline_reward = rew_val
            self._last_reward = rew_val

        reward_gain = (
            (self._last_reward - self._baseline_reward)
            if (self._last_reward is not None and self._baseline_reward is not None)
            else 0.0
        )

        for key in _NEG_FP_KEYS:
            if key not in metrics:
                continue
            val = _as_float(metrics[key])
            if val is None:
                continue
            if key not in self._baseline_neg_fp:
                self._baseline_neg_fp[key] = val
            drift = val - self._baseline_neg_fp[key]
            if reward_gain >= cfg.reward_gain_min and (
                drift >= cfg.neg_fp_drift_threshold or val > cfg.neg_fp_max
            ):
                self._emit(
                    HealthAlert(
                        code="reward_hacking_drift",
                        severity="critical",
                        step=step,
                        metric=key,
                        value=val,
                        threshold=cfg.neg_fp_max,
                        message=(
                            f"Train reward rose (+{reward_gain:.3f}) while {key} diverged to "
                            f"{val:.3f} (delta +{drift:.3f} from baseline {self._baseline_neg_fp[key]:.3f})."
                        ),
                        hint=(
                            "Inspect negative-class rollouts for oversmash or blanket refusal; "
                            "increase negative-class penalty or calibrate logits on a held-out split."
                        ),
                    ),
                    step_alerts,
                )

        hack_key, hack_val = _first_float(metrics, _HACK_KEYS)
        if hack_val is not None and hack_val > cfg.hack_rate_threshold:
            self._emit(
                HealthAlert(
                    code="reward_hacking_drift",
                    severity="critical",
                    step=step,
                    metric=hack_key or "hack_rate",
                    value=hack_val,
                    threshold=cfg.hack_rate_threshold,
                    message=f"Verifier hack rate exceeded threshold ({hack_key}={hack_val:.3f} > {cfg.hack_rate_threshold:.3f}).",
                    hint="Inspect flagged completions immediately; patch the verifier hole before resuming RL.",
                ),
                step_alerts,
            )

        # 3b. Format / JSON validity collapse
        fmt_key, fmt_val = _first_float(metrics, _FORMAT_KEYS)
        if fmt_val is not None:
            if self._min_format_valid is None or fmt_val < self._min_format_valid:
                self._min_format_valid = fmt_val
            if fmt_val < cfg.min_format_valid:
                self._emit(
                    HealthAlert(
                        code="format_collapse",
                        severity="critical",
                        step=step,
                        metric=fmt_key or "format_valid_rate",
                        value=fmt_val,
                        threshold=cfg.min_format_valid,
                        message=(
                            f"Structured output validity collapsed ({fmt_key}={fmt_val:.3f} < "
                            f"{cfg.min_format_valid:.3f})."
                        ),
                        hint="Check completion truncation, chat template formatting, or schema reward weight.",
                    ),
                    step_alerts,
                )

        return step_alerts

    def analyze_records(self, records: Iterable[Mapping[str, Any]]) -> HealthReport:
        self.reset()
        for idx, rec in enumerate(records, start=1):
            step_val = rec.get("step", idx)
            step = int(step_val) if isinstance(step_val, (int, float)) else idx
            self.update(step, rec)
        return self.report()

    def analyze_log(self, path: str | Path) -> HealthReport:
        return self.analyze_records(load_records(path))

    def report(self) -> HealthReport:
        mean_zero_std = (
            sum(self._zero_std_values) / len(self._zero_std_values)
            if self._zero_std_values
            else None
        )
        reward_delta = (
            self._last_reward - self._baseline_reward
            if (self._last_reward is not None and self._baseline_reward is not None)
            else None
        )
        return HealthReport(
            steps_analyzed=self._steps,
            alerts=list(self._alerts),
            max_zero_std_streak=self._max_zero_std_streak,
            mean_frac_reward_zero_std=mean_zero_std,
            max_kl=self._max_kl,
            reward_delta=reward_delta,
            min_format_valid=self._min_format_valid,
        )

    def on_log(self, args: Any, state: Any, control: Any, logs: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        if not logs:
            return control
        step = getattr(state, "global_step", None)
        step_alerts = self.update(step, logs)
        if self.config.stop_on_critical and any(a.severity == "critical" for a in step_alerts):
            if control is not None and hasattr(control, "should_training_stop"):
                control.should_training_stop = True
        return control

    def as_trainer_callback(self) -> Any:
        return GRPOHealthCallback(monitor=self)


def _get_trainer_callback_base() -> type:
    try:
        from transformers import TrainerCallback  # type: ignore[import-not-found]

        return TrainerCallback
    except Exception:  # noqa: BLE001
        return object


class GRPOHealthCallback(_get_trainer_callback_base()):  # type: ignore[misc]
    """Drop-in `transformers.TrainerCallback` wrapper around `GRPOHealthMonitor`."""

    def __init__(
        self,
        config: HealthConfig | None = None,
        monitor: GRPOHealthMonitor | None = None,
        on_alert: Callable[[HealthAlert], None] | None = None,
    ) -> None:
        self.monitor = monitor or GRPOHealthMonitor(config=config, on_alert=on_alert)

    def on_log(self, args: Any, state: Any, control: Any, logs: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        return self.monitor.on_log(args, state, control, logs=logs, **kwargs)


def analyze_grpo_log(path: str | Path, config: HealthConfig | None = None) -> HealthReport:
    """Convenience helper to analyze a TRL/Unsloth JSON or JSONL log file."""
    return GRPOHealthMonitor(config=config).analyze_log(path)


def _detect_key(records: Sequence[Mapping[str, Any]], candidates: Sequence[str]) -> str | None:
    if not records:
        return None
    for key in candidates:
        if all(key in row for row in records):
            return key
    for key in candidates:
        if any(key in row for row in records):
            return key
    return None


def _canonical_prediction(row: Mapping[str, Any], pred_key: str | None) -> Any:
    if pred_key is not None and pred_key in row:
        return row[pred_key]
    if "spans" in row and isinstance(row["spans"], list):
        return sorted(
            (str(span.get("label", "")), tuple(span.get("bbox", [])))
            for span in row["spans"]
            if isinstance(span, Mapping)
        )
    return None


def _extract_numeric_vector(value: Any) -> list[float] | None:
    if not isinstance(value, list) or not value:
        return None
    out: list[float] = []
    for item in value:
        fv = _as_float(item)
        if fv is None:
            return None
        out.append(fv)
    return out


def check_merge_shift(
    before_path: str | Path,
    after_path: str | Path,
    *,
    id_key: str | None = None,
    pred_key: str | None = None,
    label_key: str | None = None,
    score_key: str | None = None,
    logit_key: str | None = None,
    max_disagreement: float = 0.02,
    max_metric_drop: float = 0.02,
    max_logit_delta: float | None = None,
) -> MergeShiftReport:
    """Compare pre-merge (e.g. NF4+LoRA) and post-merge (BF16/GGUF) prediction JSONL files."""
    before_rows = load_records(before_path)
    after_rows = load_records(after_path)

    resolved_id_key = id_key or _detect_key(before_rows, _DEFAULT_ID_KEYS) or _detect_key(after_rows, _DEFAULT_ID_KEYS)
    if resolved_id_key is None:
        raise ValueError("Could not detect record ID key; pass id_key explicitly.")

    before_by_id = {str(r[resolved_id_key]): r for r in before_rows if resolved_id_key in r}
    after_by_id = {str(r[resolved_id_key]): r for r in after_rows if resolved_id_key in r}

    shared_ids = sorted(set(before_by_id) & set(after_by_id))
    missing_in_after = len(set(before_by_id) - set(after_by_id))
    missing_in_before = len(set(after_by_id) - set(before_by_id))
    if not shared_ids:
        raise ValueError(f"No overlapping IDs found under key '{resolved_id_key}'.")

    shared_before = [before_by_id[i] for i in shared_ids]
    shared_after = [after_by_id[i] for i in shared_ids]

    resolved_pred_key = pred_key or _detect_key(shared_before, _DEFAULT_PRED_KEYS)
    resolved_label_key = label_key or _detect_key(shared_before, _DEFAULT_LABEL_KEYS)
    resolved_score_key = score_key or _detect_key(shared_before, _DEFAULT_SCORE_KEYS)
    resolved_logit_key = logit_key or _detect_key(shared_before, _DEFAULT_LOGIT_KEYS)

    changed_ids: list[str] = []
    correct_before = 0
    correct_after = 0
    label_total = 0
    scores_before: list[float] = []
    scores_after: list[float] = []
    logit_diffs: list[float] = []
    spans_before = 0
    spans_after = 0
    has_spans = all(isinstance(r.get("spans"), list) for r in shared_before) and all(
        isinstance(r.get("spans"), list) for r in shared_after
    )

    for rec_id, b_row, a_row in zip(shared_ids, shared_before, shared_after):
        b_pred = _canonical_prediction(b_row, resolved_pred_key)
        a_pred = _canonical_prediction(a_row, resolved_pred_key)
        if b_pred != a_pred:
            changed_ids.append(rec_id)

        if resolved_label_key is not None and resolved_label_key in b_row and resolved_pred_key is not None:
            gold = b_row[resolved_label_key]
            if gold is not None:
                label_total += 1
                if b_pred == gold:
                    correct_before += 1
                if a_pred == gold:
                    correct_after += 1

        if resolved_score_key is not None and resolved_score_key in b_row and resolved_score_key in a_row:
            sb = _as_float(b_row[resolved_score_key])
            sa = _as_float(a_row[resolved_score_key])
            if sb is not None and sa is not None:
                scores_before.append(sb)
                scores_after.append(sa)

        if resolved_logit_key is not None and resolved_logit_key in b_row and resolved_logit_key in a_row:
            vb = _extract_numeric_vector(b_row[resolved_logit_key])
            va = _extract_numeric_vector(a_row[resolved_logit_key])
            if vb is not None and va is not None and len(vb) == len(va):
                logit_diffs.append(max(abs(x - y) for x, y in zip(vb, va)))

        if has_spans:
            spans_before += len(b_row["spans"])
            spans_after += len(a_row["spans"])

    n_compared = len(shared_ids)
    disagreement_rate = len(changed_ids) / n_compared
    exact_agreement = 1.0 - disagreement_rate

    acc_before = (correct_before / label_total) if label_total else None
    acc_after = (correct_after / label_total) if label_total else None
    acc_delta = (acc_after - acc_before) if (acc_before is not None and acc_after is not None) else None

    mean_score_before = (sum(scores_before) / len(scores_before)) if scores_before else None
    mean_score_after = (sum(scores_after) / len(scores_after)) if scores_after else None
    mean_score_delta = (
        mean_score_after - mean_score_before
        if (mean_score_before is not None and mean_score_after is not None)
        else None
    )

    mean_max_logit_diff = (sum(logit_diffs) / len(logit_diffs)) if logit_diffs else None
    max_logit_diff = max(logit_diffs) if logit_diffs else None

    span_count_before = spans_before if has_spans else None
    span_count_after = spans_after if has_spans else None
    span_count_delta = (spans_after - spans_before) if has_spans else None

    alert: HealthAlert | None = None
    if acc_delta is not None and -acc_delta > max_metric_drop:
        alert = HealthAlert(
            code="merge_shift_detected",
            severity="critical",
            step=None,
            metric="accuracy_delta",
            value=acc_delta,
            threshold=-max_metric_drop,
            message=(
                f"Post-merge accuracy dropped by {acc_delta:+.4f} "
                f"({acc_before:.4f} -> {acc_after:.4f}; {len(changed_ids)}/{n_compared} predictions changed)."
            ),
            hint=(
                "Re-verify NF4->BF16 merge parity across serving engines; train in BF16 or "
                "re-evaluate merged weights before shipping GGUF/vLLM exports."
            ),
        )
    elif mean_score_delta is not None and -mean_score_delta > max_metric_drop:
        alert = HealthAlert(
            code="merge_shift_detected",
            severity="critical",
            step=None,
            metric="mean_score_delta",
            value=mean_score_delta,
            threshold=-max_metric_drop,
            message=(
                f"Post-merge mean score dropped by {mean_score_delta:+.4f} "
                f"({mean_score_before:.4f} -> {mean_score_after:.4f})."
            ),
            hint="Verify LoRA tensor merge coverage and compare against merged BF16 before quantizing.",
        )
    elif disagreement_rate > max_disagreement:
        alert = HealthAlert(
            code="merge_shift_detected",
            severity="critical",
            step=None,
            metric="disagreement_rate",
            value=disagreement_rate,
            threshold=max_disagreement,
            message=(
                f"Pre-merge vs post-merge prediction disagreement is {disagreement_rate:.4f} "
                f"({len(changed_ids)}/{n_compared} items changed > {max_disagreement:.4f})."
            ),
            hint="Inspect changed IDs to separate NF4 dequantization merge shift from export/quantization bugs.",
        )
    elif max_logit_delta is not None and max_logit_diff is not None and max_logit_diff > max_logit_delta:
        alert = HealthAlert(
            code="merge_shift_detected",
            severity="critical",
            step=None,
            metric="max_logit_diff",
            value=max_logit_diff,
            threshold=max_logit_delta,
            message=f"Post-merge max logit diff {max_logit_diff:.4f} exceeded {max_logit_delta:.4f}.",
            hint="Check weight merge precision (NF4 dequant vs BF16) and vision projector (mmproj) merge.",
        )

    return MergeShiftReport(
        n_compared=n_compared,
        missing_in_before=missing_in_before,
        missing_in_after=missing_in_after,
        exact_agreement=exact_agreement,
        disagreement_rate=disagreement_rate,
        changed_ids=changed_ids,
        accuracy_before=acc_before,
        accuracy_after=acc_after,
        accuracy_delta=acc_delta,
        mean_score_before=mean_score_before,
        mean_score_after=mean_score_after,
        mean_score_delta=mean_score_delta,
        mean_max_logit_diff=mean_max_logit_diff,
        max_logit_diff=max_logit_diff,
        span_count_before=span_count_before,
        span_count_after=span_count_after,
        span_count_delta=span_count_delta,
        alert=alert,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GRPO/RLVR training log diagnostics and merge-shift checker.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_log = sub.add_parser("analyze", help="Analyze a TRL/Unsloth GRPO JSON or JSONL log file.")
    p_log.add_argument("log_path", help="Path to grpo_log_history.json or metrics.jsonl")
    p_log.add_argument("--zero-std-threshold", type=float, default=0.85)
    p_log.add_argument("--zero-std-patience", type=int, default=3)
    p_log.add_argument("--kl-threshold", type=float, default=1.5)
    p_log.add_argument("--min-format-valid", type=float, default=0.95)

    p_merge = sub.add_parser("merge-shift", help="Compare pre-merge vs post-merge prediction JSONL files.")
    p_merge.add_argument("before_path", help="Pre-merge predictions JSONL (e.g. NF4+LoRA)")
    p_merge.add_argument("after_path", help="Post-merge predictions JSONL (e.g. merged BF16 / GGUF)")
    p_merge.add_argument("--id-key", default=None)
    p_merge.add_argument("--pred-key", default=None)
    p_merge.add_argument("--label-key", default=None)
    p_merge.add_argument("--score-key", default=None)
    p_merge.add_argument("--logit-key", default=None)
    p_merge.add_argument("--max-disagreement", type=float, default=0.02)
    p_merge.add_argument("--max-metric-drop", type=float, default=0.02)
    p_merge.add_argument("--max-logit-delta", type=float, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "analyze":
        cfg = HealthConfig(
            zero_std_threshold=args.zero_std_threshold,
            zero_std_patience=args.zero_std_patience,
            kl_threshold=args.kl_threshold,
            min_format_valid=args.min_format_valid,
        )
        rep = analyze_grpo_log(args.log_path, config=cfg)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1

    rep = check_merge_shift(
        args.before_path,
        args.after_path,
        id_key=args.id_key,
        pred_key=args.pred_key,
        label_key=args.label_key,
        score_key=args.score_key,
        logit_key=args.logit_key,
        max_disagreement=args.max_disagreement,
        max_metric_drop=args.max_metric_drop,
        max_logit_delta=args.max_logit_delta,
    )
    print(json.dumps(rep.to_dict(), indent=2))
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

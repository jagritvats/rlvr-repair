"""Track A fix 3: 1-shot completions from more model families, at $0 marginal cost.

Reads prompts dumped by scripts/dump_prompts.py (byte-identical to scripts/frontier_baseline.py's 1-shot
messages, same shots as every existing frontier row) and writes {id, completion, latency_s, tokens...}
JSONL that eval_ladder.py --completions scores. Plain stdlib, so it runs on the Windows host where the
claude / codex CLIs live. Resumable: ids already in --out are skipped.

Providers
  opencode  opencode-go (OpenAI-compatible). Same payload as frontier_baseline.call_opencode
            (temperature 0, thinking disabled unless --thinking, max_tokens 4096). Key read at runtime
            from --env-file; never written anywhere. Hard budget: a shared call counter
            (runs/models/opencode_calls.json, every HTTP request counts, including /models and retries)
            refuses to exceed --budget (default 350). Any HTTP 429 stops the run immediately (no retry).
            A call billed to anything but the Go plan also stops the run.
  claude    `claude -p --model <m>` with no tools, no MCP, no session persistence, run in an empty temp
            dir. The task's system message is passed as --system-prompt; the 1-shot conversation is
            flattened into the prompt exactly as frontier_baseline.call_claude_cli does.
  codex     `codex exec -m <m> --sandbox read-only` in an empty temp dir, ephemeral, flattened prompt on
            stdin (same flattening, system message first).
  grok      `grok -p -m <m> --output-format json` (Grok Build CLI) headless in a fresh empty dir under
            ../models_runs/grok, all 24 built-in tools removed (--disallowed-tools ... --deny "*"), web search, subagents, memory
            and plan mode off, --max-turns 1. The task's system message is passed as
            --system-prompt-override; the 1-shot conversation is flattened exactly as for claude and sent
            on stdin. Every CLI invocation is counted in runs/models/grok_calls_<model>.json. A rate-limit / quota
            error stops the run immediately (no retry).

  python scripts/more_models_gen.py --list-models --env-file D:/dev/research/.env
  python scripts/more_models_gen.py --provider opencode --model qwen4-max --prompts runs/prompts/ood.jsonl \
      --out results/models/completions/ood/qwen4-max.jsonl --env-file D:/dev/research/.env
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPENCODE_GO = "https://opencode.ai/inference/go/openai/v1"
USER_AGENT = "rlvr-bench/0.1"
COUNTER = os.path.join(ROOT, "runs", "models", "opencode_calls.json")
_lock = threading.Lock()
STOP = threading.Event()


class Stop(Exception):
    pass


def load_env_file(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def reserve_call(budget: int, tag: str) -> int:
    """Atomically count one opencode HTTP request; refuse past the budget."""
    with _lock:
        os.makedirs(os.path.dirname(COUNTER), exist_ok=True)
        d = json.load(open(COUNTER)) if os.path.exists(COUNTER) else {"total": 0, "by_tag": {}}
        if d["total"] >= budget:
            STOP.set()
            raise Stop(f"opencode budget exhausted ({d['total']}/{budget})")
        d["total"] += 1
        d["by_tag"][tag] = d["by_tag"].get(tag, 0) + 1
        json.dump(d, open(COUNTER, "w"), indent=1)
        return d["total"]


def opencode_request(path: str, payload: dict | None, session: str, budget: int, tag: str) -> dict:
    key = os.environ.get("OPENCODE_API_KEY")
    if not key:
        raise SystemExit("OPENCODE_API_KEY not set (use --env-file)")
    headers = {"Authorization": f"Bearer {key}", "x-opencode-session": session, "User-Agent": USER_AGENT}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    for attempt in range(3):
        if STOP.is_set():
            raise Stop("stopped")
        reserve_call(budget, tag)
        req = urllib.request.Request(OPENCODE_GO + path, data=data, method="POST" if data else "GET", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code == 429:
                STOP.set()
                raise Stop(f"HTTP 429 (stopping all opencode work): {msg}") from None
            if e.code in (500, 502, 503, 504) and attempt < 2:
                time.sleep(10 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (TimeoutError, ConnectionError, urllib.error.URLError) as e:
            if attempt < 2:
                time.sleep(10 * (attempt + 1))
                continue
            raise RuntimeError(f"network: {e}") from None
    raise RuntimeError("unreachable")


def call_opencode(messages, model, session, max_tokens, thinking, budget):
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if thinking is False:
        payload["thinking"] = {"type": "disabled"}
    d = opencode_request("/chat/completions", payload, session, budget, model)
    usage = d.get("usage") or {}
    billing = usage.get("opencode") or {}
    src = billing.get("billing_source")
    if src not in (None, "go"):
        STOP.set()
        raise Stop(f"call billed to {src!r} (list_cost={billing.get('list_cost')}); stopping to keep $0 spend")
    choice = d["choices"][0]
    return choice["message"].get("content") or "", {
        "billing_source": src, "list_cost": billing.get("list_cost"), "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "reasoning_chars": len(choice["message"].get("reasoning_content") or "")}


def flatten(messages, include_system: bool) -> str:
    # identical to frontier_baseline.call_claude_cli
    parts = [f"[SYSTEM]\n{messages[0]['content']}"] if include_system else []
    for m in messages[1:]:
        parts.append(f"[{m['role'].upper()}]\n{m['content']}")
    parts.append("[ASSISTANT]\n(Answer now, following the output contract exactly. Do not use tools.)")
    return "\n\n".join(parts)


def call_claude(messages, model):
    tmp = tempfile.mkdtemp(prefix="rlvr-claude-")
    try:
        cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--max-turns", "1",
               "--tools", "", "--strict-mcp-config", "--no-session-persistence",
               "--system-prompt", messages[0]["content"]]
        r = subprocess.run(cmd, input=flatten(messages, include_system=False), capture_output=True, text=True,
                           timeout=900, encoding="utf-8", cwd=tmp, shell=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if r.returncode != 0:
        raise RuntimeError(f"claude -p rc={r.returncode}: {r.stderr[-300:]} {r.stdout[-300:]}")
    d = json.loads(r.stdout)
    u = d.get("usage") or {}
    return d.get("result", "") or "", {
        "billing_source": "claude-plan", "cost_usd_reported": d.get("total_cost_usd"),
        "prompt_tokens": (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
        + (u.get("cache_creation_input_tokens") or 0),
        "cached_tokens": u.get("cache_read_input_tokens"), "completion_tokens": u.get("output_tokens"),
        "num_turns": d.get("num_turns"), "is_error": d.get("is_error"), "stop_reason": d.get("stop_reason"),
        "model_usage": list((d.get("modelUsage") or {}).keys())}


def call_codex(messages, model):
    tmp = tempfile.mkdtemp(prefix="rlvr-codex-")
    out = os.path.join(tempfile.gettempdir(), f"rlvr-codex-last-{uuid.uuid4().hex}.txt")
    try:
        exe = shutil.which("codex") or "codex"
        cmd = [exe, "exec", "-m", model, "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral",
               "--json", "-C", tmp, "-o", out, "-"]
        r = subprocess.run(cmd, input=flatten(messages, include_system=True), capture_output=True, text=True,
                           timeout=900, encoding="utf-8", cwd=tmp)
        text = open(out, encoding="utf-8").read() if os.path.exists(out) else ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if os.path.exists(out):
            os.remove(out)
    usage, n_cmds, err = {}, 0, None
    for line in r.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "turn.completed":
            usage = ev.get("usage") or {}
        if ev.get("type") in ("item.started", "item.completed") and (ev.get("item") or {}).get("type") == "command_execution":
            n_cmds += 1
        if ev.get("type") in ("error", "turn.failed"):
            err = json.dumps(ev)[:300]
    if r.returncode != 0 and not text:
        raise RuntimeError(f"codex rc={r.returncode}: {err or r.stderr[-300:]}")
    return text, {"billing_source": "codex-plan", "prompt_tokens": usage.get("input_tokens"),
                  "cached_tokens": usage.get("cached_input_tokens"), "completion_tokens": usage.get("output_tokens"),
                  "reasoning_tokens": usage.get("reasoning_output_tokens"), "tool_commands": n_cmds,
                  "codex_error": err}


GROK = os.environ.get("GROK_BIN", os.path.expanduser("~/.grok/bin/grok.exe" if os.name == "nt" else "~/.grok/bin/grok"))
GROK_RUN_DIR = os.path.join(os.path.dirname(ROOT), "models_runs", "grok")
RATE_LIMIT_MARKERS = ("429", "rate limit", "rate_limit", "ratelimit", "too many requests", "quota",
                      "usage limit", "limit reached")
# every built-in tool grok 1.0.92 sends (session tool_definitions.json); `--tools ""` does not remove them
GROK_TOOLS = ["run_terminal_command", "read_file", "search_replace", "list_dir", "grep", "kill_command_or_subagent",
              "todo_write", "get_command_or_subagent_output", "scheduler_create", "scheduler_delete", "scheduler_list",
              "monitor", "search_tool", "use_tool", "workflow", "enter_plan_mode", "exit_plan_mode",
              "ask_user_question", "send_feedback", "image_gen", "image_edit", "image_to_video",
              "reference_to_video", "write"]


def count_grok_call(tag: str) -> None:
    # one counter file per model: lanes for different models run as separate processes
    path = os.path.join(ROOT, "runs", "models", f"grok_calls_{tag}.json")
    with _lock:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        d = json.load(open(path)) if os.path.exists(path) else {"total": 0, "by_tag": {}}
        d["total"] += 1
        d["by_tag"][tag] = d["by_tag"].get(tag, 0) + 1
        with open(path, "w") as f:
            json.dump(d, f, indent=1)


def call_grok(messages, model):
    os.makedirs(GROK_RUN_DIR, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="rlvr-grok-", dir=GROK_RUN_DIR)
    try:
        cmd = [GROK, "-m", model, "--output-format", "json", "--disable-web-search", "--no-subagents",
               "--no-memory", "--no-plan", "--max-turns", "1", "--disallowed-tools", ",".join(GROK_TOOLS), "--deny", "*",
               "--system-prompt-override", messages[0]["content"], "-p"]
        if STOP.is_set():
            raise Stop("stopped")
        count_grok_call(model)
        r = subprocess.run(cmd, input=flatten(messages, include_system=False), capture_output=True, text=True,
                           timeout=900, encoding="utf-8", cwd=tmp, shell=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    blob = (r.stderr or "") + (r.stdout or "")
    try:
        d = json.loads(r.stdout)
    except ValueError:
        d = None
    if r.returncode != 0 or d is None or d.get("error"):
        if any(k in blob.lower() for k in RATE_LIMIT_MARKERS):
            STOP.set()
            raise Stop(f"grok rate limit / quota (stopping): rc={r.returncode} {blob[-400:]}")
        raise RuntimeError(f"grok rc={r.returncode}: {r.stderr[-300:]} {r.stdout[-300:]}")
    u = d.get("usage") or {}
    return d.get("text", "") or "", {
        "billing_source": "grok-plan", "cost_usd_reported": d.get("total_cost_usd"),
        "prompt_tokens": (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
        + (u.get("cache_creation_input_tokens") or 0),
        "cached_tokens": u.get("cache_read_input_tokens"), "completion_tokens": u.get("output_tokens"),
        "reasoning_tokens": u.get("reasoning_tokens"), "num_turns": d.get("num_turns"),
        "stop_reason": d.get("stopReason"), "model_usage": list((d.get("modelUsage") or {}).keys()),
        "tool_calls": sum(1 for k in ("toolCalls", "tool_calls") for _ in (d.get(k) or []))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["opencode", "claude", "codex", "grok"])
    ap.add_argument("--model")
    ap.add_argument("--prompts")
    ap.add_argument("--out")
    ap.add_argument("--label", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--omit-thinking-field", action="store_true",
                    help="send no thinking field (providers that reject it, e.g. google); model default applies")
    ap.add_argument("--budget", type=int, default=350)
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--list-models", action="store_true")
    a = ap.parse_args(argv)
    if a.env_file:
        load_env_file(a.env_file)
    session = f"rlvr-models-{uuid.uuid4().hex[:12]}"
    if a.list_models:
        d = opencode_request("/models", None, session, a.budget, "list-models")
        for m in d.get("data", []):
            print(m.get("id"))
        return 0

    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    if a.limit:
        prompts = prompts[: a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [p for p in prompts if p["id"] not in done]
    label = a.label or (f"{a.provider}:{a.model}{'+thinking' if a.thinking else ''}"
                        f"{'+provider-default-thinking' if a.omit_thinking_field else ''}")
    print(f"{label}: {len(todo)} to generate ({len(done)} done)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def work(p):
        if STOP.is_set():
            raise Stop("stopped")
        t0 = time.time()
        if a.provider == "opencode":
            think = None if a.omit_thinking_field else a.thinking
            text, meta = call_opencode(p["messages"], a.model, session, a.max_tokens, think, a.budget)
        elif a.provider == "claude":
            text, meta = call_claude(p["messages"], a.model)
        elif a.provider == "grok":
            text, meta = call_grok(p["messages"], a.model)
        else:
            text, meta = call_codex(p["messages"], a.model)
        return {"id": p["id"], "completion": text, "latency_s": time.time() - t0, "label": label,
                "shot_ids": p["shot_ids"], **meta}

    n, errors = 0, 0
    with ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "a", encoding="utf-8") as f:
        futs = {ex.submit(work, p): p["id"] for p in todo}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Stop as e:
                print(f"  STOP {futs[fut]}: {e}", flush=True)
                continue
            except Exception as e:  # keep going; a rerun retries missing ids
                errors += 1
                print(f"  ERROR {futs[fut]}: {e}", flush=True)
                continue
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            warn = "  EMPTY" if not rec["completion"].strip() else ""
            print(f"  {n}/{len(todo)} {rec['id']} {rec['latency_s']:.1f}s out_tok={rec.get('completion_tokens')}"
                  f" finish={rec.get('finish_reason', rec.get('stop_reason'))}{warn}", flush=True)
    print(f"done: {n} written, {errors} errors, stopped={STOP.is_set()}", flush=True)
    return 2 if STOP.is_set() else (1 if errors else 0)


if __name__ == "__main__":
    sys.exit(main())

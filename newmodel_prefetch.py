"""Background weight prefetch for the newmodel_passk phase: started before the pip install so the ~29 GB of
weights download while the stack installs and while the first model generates. Uses the HF cache that vLLM
reads (file locks make a concurrent vLLM download of the same file wait instead of duplicating it).

  python newmodel_prefetch.py Qwen/Qwen3.5-9B ibm-granite/granite-4.2-8b-fp8
"""
import sys
import time

PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "tokenizer*", "vocab*", "merges*"]


def main() -> int:
    from huggingface_hub import snapshot_download   # imported up front: pip may upgrade the hub meanwhile
    for repo in sys.argv[1:]:
        for attempt in range(1, 5):
            t0 = time.time()
            try:
                path = snapshot_download(repo, allow_patterns=PATTERNS, max_workers=8)
                print(f"[prefetch] {repo} -> {path} in {time.time() - t0:.0f}s", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[prefetch] {repo} attempt {attempt} failed after {time.time() - t0:.0f}s: {e!r}", flush=True)
                time.sleep(20)
    print("[prefetch] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

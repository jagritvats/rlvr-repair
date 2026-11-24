"""Build bundle.tar.gz of the repo (tracked + untracked-not-ignored files), forcing LF.

Usage: python scripts/make_bundle.py [out_path] [--with-data]
"""
import io
import os
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT_EXT = {".py", ".sql", ".md", ".json", ".jsonl", ".txt", ".sh", ".toml", ".cfg", ".yaml", ".yml"}
SKIP_PREFIX = ("out/", "runs/", "bundle")


def files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f and not f.startswith(SKIP_PREFIX) and os.path.isfile(os.path.join(ROOT, f))]


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(ROOT, "bundle.tar.gz")
    n = 0
    with tarfile.open(out, "w:gz") as tar:
        for f in files():
            data = open(os.path.join(ROOT, f), "rb").read()
            if os.path.splitext(f)[1] in TEXT_EXT:
                data = data.replace(b"\r\n", b"\n")
            ti = tarfile.TarInfo(f)
            ti.size = len(data)
            ti.mode = 0o644
            tar.addfile(ti, io.BytesIO(data))
            n += 1
    print(f"wrote {out} ({n} files, {os.path.getsize(out)/1024:.1f} KiB)")


if __name__ == "__main__":
    main()

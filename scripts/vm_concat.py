"""Run on a VM via colab exec: reassemble an upload split into parts (atomic rename after a size check).
Env: PARTS_PREFIX (e.g. /content/parts/part_), DEST, EXPECT_BYTES"""
import glob
import os
import shutil

prefix, dest, want = os.environ["PARTS_PREFIX"], os.environ["DEST"], int(os.environ["EXPECT_BYTES"])
parts = sorted(glob.glob(prefix + "*"))
tmp = dest + ".assembling"
with open(tmp, "wb") as out:
    for p in parts:
        with open(p, "rb") as f:
            shutil.copyfileobj(f, out)
size = os.path.getsize(tmp)
print(f"parts={len(parts)} size={size} want={want}", flush=True)
if size == want:
    os.replace(tmp, dest)
    print("CONCAT_OK", dest, flush=True)
else:
    print("CONCAT_SIZE_MISMATCH", flush=True)

# optional: extract the assembled tarball and atomically rename into place (EXTRACT_TO=/content/adapters)
dst_dir = os.environ.get("EXTRACT_TO")
if dst_dir and size == want:
    import tarfile
    tmpd = dst_dir + ".tmp"
    shutil.rmtree(tmpd, ignore_errors=True)
    os.makedirs(tmpd)
    with tarfile.open(dest) as t:
        t.extractall(tmpd, filter="data")
    inner = os.path.join(tmpd, os.path.basename(dst_dir))
    os.replace(inner if os.path.isdir(inner) else tmpd, dst_dir)
    print("EXTRACT_OK", dst_dir, sorted(os.listdir(dst_dir)), flush=True)

"""Data v2 (DATA_V2.md): determinism, integrity, minimal-diff properties, contamination guard, and execution
(reference passes / negatives fail under Verifier v2) on a stratified sample of the committed splits."""
import collections
import copy
import hashlib
import json
import os
import random
import re

import pytest

from harness.contract import oracle_completion
from rlvr.format import parse_completion
from tasks import pg_rls_migrations as pg
from tasks.gen.rls_gen import OWNER_REQ_CLARIFIED
from tasks.gen_v2 import contamination as C
from tasks.gen_v2 import metrics as M
from tasks.gen_v2 import mig_v2, rls_v2

V2 = pg.split_dir("v2")
SMALL_R = {"train": 12, "val": 3, "test": 3}
SMALL_M = {"train": 10, "val": 3, "test": 3}


def load(split):
    with open(os.path.join(V2, f"{split}.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def data():
    return {s: load(s) for s in ("train", "val", "test")}


def test_deterministic():
    a = json.dumps(rls_v2.generate(3, SMALL_R) + mig_v2.generate(3, SMALL_M), sort_keys=True)
    b = json.dumps(rls_v2.generate(3, SMALL_R) + mig_v2.generate(3, SMALL_M), sort_keys=True)
    assert a == b


def test_select_v2(monkeypatch):
    monkeypatch.setenv("RLVR_DATA_VERSION", "v2")
    assert pg.PgRlsMigrations().data_dir.endswith("pg_rls_migrations_v2")
    assert pg.ood_jsonl() == "data/pg_rls_migrations_ood_v1.1/ood.jsonl"


def test_manifest(data):
    man = json.load(open(os.path.join(V2, "manifest.json"), encoding="utf-8"))
    assert man["version"] == "v2" and man["verifier"] == "v2"
    for split, meta in man["splits"].items():
        body = open(os.path.join(V2, f"{split}.jsonl"), "rb").read()
        assert hashlib.sha256(body).hexdigest() == meta["sha256"]
        assert meta["n"] == len(data[split])
    assert 1500 <= man["splits"]["train"]["n"] <= 3000
    for f, h in man["generator_sha256"].items():
        assert hashlib.sha256(open(os.path.join(pg._ROOT, f), "rb").read()).hexdigest() == h, f"{f} changed since build"


def test_splits_disjoint(data):
    themes = {s: {t["template_id"] for t in ts} for s, ts in data.items()}
    tabs = {s: {m.lower() for t in ts for m in re.findall(r"CREATE TABLE\s+(?:\w+\.)?(\w+)", t["setup_sql"])}
            for s, ts in data.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not themes[a] & themes[b]
        assert not tabs[a] & tabs[b]
    ids = [t["id"] for ts in data.values() for t in ts]
    assert len(ids) == len(set(ids))


def test_prompts_and_targets(data):
    for t in data["train"][:400]:
        assert "Reasoning:" in t["prompt"] and "```sql" in t["prompt"]
        if t["family"] == "rls":
            assert OWNER_REQ_CLARIFIED in t["prompt"]
        comp = oracle_completion(t)
        p = parse_completion(comp)
        assert p.format_ok, (t["id"], p.reasons)
        assert comp.startswith(t["reference_reasoning"])
        assert len(t["prompt"]) <= 6200


def test_minimal_diff_properties(data):
    rls = [t for t in data["train"] if t["family"] == "rls"]
    shapes = [M.patch_shape(t) for t in rls]
    assert sum(s["drops_all_on_every_table"] for s in shapes) / len(shapes) < 0.02
    assert sum(s["drops_all_on_some_table"] for s in shapes) / len(shapes) < 0.15
    assert sum(t["meta"]["drop_all_negative"] for t in rls) / len(rls) > 0.8
    pol_rx = re.compile(r'CREATE POLICY\s+("[^"]+"|\w+)\s+ON\s+([\w.]+)(.*?);', re.S)
    for t in rls:
        setup = {(m.group(1), m.group(2)): m.group(3) for m in pol_rx.finditer(t["setup_sql"])}
        for m in re.finditer(r'DROP POLICY\s+("[^"]+"|\w+)\s+ON\s+([\w.]+);', t["reference_patch"]):
            body = setup.get((m.group(1), m.group(2)), "")
            assert "TO auditor" not in body and "TO service_admin" not in body, (t["id"], m.group(0))


def test_contamination_guard_committed(data):
    refs = C.load_references()
    res = C.check([t for ts in data.values() for t in ts], refs, combos_blocked=rls_v2.BLOCKED_SINGLE)
    assert not res["problems"], res["problems"][:10]


def test_contamination_guard_catches_planted_names(data):
    refs = C.load_references(hard_dir="")
    ood = [t for s, t in refs["sim_refs"] if s == "ood"]
    planted = copy.deepcopy(next(t for t in data["train"] if t["family"] == "rls"))
    planted["id"] = "planted"
    planted["setup_sql"] += "\nCREATE TABLE vineyard_blocks (id int);\n"
    hits = C.name_hits(planted, refs)
    assert any("vineyard" in h for h in hits)
    dup = copy.deepcopy(next(t for t in ood if t["family"] == "rls"))
    dup["id"] = "dup"
    res = C.check([dup], refs)
    assert res["problems"]              # an OOD task copied into training is rejected (names and similarity)


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_execution_sample(conn, data, split):
    rng = random.Random(f"exec-{split}")
    by = collections.defaultdict(list)
    for t in data[split]:
        by[(t["family"], len(t["bugs"]))].append(t)
    sample = [rng.choice(v) for _, v in sorted(by.items())] + rng.sample(data[split], 4)
    for t in sample:
        r = pg.verify(conn, t, t["reference_patch"], raw_sql=True)
        assert r.strict_pass, (t["id"], r.error, r.details[:5])
        for i, n in enumerate(t["negative_patches"]):
            r = pg.verify(conn, t, n, raw_sql=True)
            assert not r.strict_pass, (t["id"], i)

"""Data v1 / v1.1 selection and integrity (DATA_VERSIONS.md). No database needed."""
import hashlib
import json
import os

import pytest

from tasks import pg_rls_migrations as pg
from tasks.gen.rls_gen import OWNER_REQ_CLARIFIED, OWNER_REQ_FROZEN


def test_default_is_v1(monkeypatch):
    monkeypatch.delenv("RLVR_DATA_VERSION", raising=False)
    assert pg.PgRlsMigrations().data_dir == pg.DATA_DIR == pg.split_dir("v1")
    assert pg.ood_jsonl() == "data/pg_rls_migrations_ood/ood.jsonl"


def test_select_v11(monkeypatch):
    monkeypatch.setenv("RLVR_DATA_VERSION", "v1.1")
    assert pg.PgRlsMigrations().data_dir.endswith("pg_rls_migrations_v1.1")
    assert pg.ood_jsonl() == "data/pg_rls_migrations_ood_v1.1/ood.jsonl"
    assert pg.PgRlsMigrations(data_dir="/x").data_dir == "/x"           # explicit dir wins
    assert pg.PgRlsMigrations(data_version="v1").data_dir == pg.DATA_DIR  # explicit version wins over env
    monkeypatch.setenv("RLVR_DATA_VERSION", "v9")
    with pytest.raises(ValueError):
        pg.PgRlsMigrations()


@pytest.mark.parametrize("version", ["v1", "v1.1"])
def test_manifest_sha_and_wording(version):
    d = pg.split_dir(version)
    man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    want, other = (OWNER_REQ_FROZEN, OWNER_REQ_CLARIFIED) if version == "v1" else (OWNER_REQ_CLARIFIED, OWNER_REQ_FROZEN)
    for split, meta in man["splits"].items():
        body = open(os.path.join(d, f"{split}.jsonl"), "rb").read()
        assert hashlib.sha256(body).hexdigest() == meta["sha256"]
        rls = [json.loads(l)["prompt"] for l in body.decode("utf-8").splitlines() if '"family": "rls"' in l]
        assert rls and all(want in p and other not in p for p in rls)
    ood = os.path.join(pg._ROOT, pg.ood_jsonl(version))
    oman = json.load(open(os.path.join(os.path.dirname(ood), "manifest.json"), encoding="utf-8"))
    assert hashlib.sha256(open(ood, "rb").read()).hexdigest() == oman["sha256"]

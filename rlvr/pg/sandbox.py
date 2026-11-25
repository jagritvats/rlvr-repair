"""Ephemeral userspace PostgreSQL clusters for verifiers (no Docker).

Runs initdb/pg_ctl as an unprivileged OS user (default ``postgres``) when the
current process is root (Colab kernels run as root and initdb refuses root).
The server listens only on a private unix socket directory; fsync is off
because every cluster is disposable.

Layout: one cluster, ``n_workers`` databases ``w0..wN``. Each verifier worker
owns one database + one connection, so rollouts on different workers never
contend for locks (CREATE INDEX CONCURRENTLY only waits on transactions in its
own database).
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field

import psycopg

# Roles shared by every task. Probes run as these; patches may never alter them.
# v2 adds auditor / service_admin (used by the OOD suite's multi-policy tasks; unused in-distribution).
APP_ROLES = ("app_user", "anon", "auditor", "service_admin")


def find_pgbin() -> str:
    env = os.environ.get("PGBIN")
    if env:
        return env
    cands = glob.glob("/usr/lib/postgresql/*/bin")
    if not cands:
        raise RuntimeError("PostgreSQL binaries not found (apt-get install -y postgresql)")
    return sorted(cands, key=lambda p: int(p.rstrip("/").split("/")[-2]))[-1]


@dataclass
class PgCluster:
    name: str = "c0"
    base: str = "/tmp/pgsandbox"
    port: int = 5433
    run_as: str = "postgres"
    n_workers: int = 2
    pgbin: str = field(default_factory=find_pgbin)

    @property
    def root(self) -> str:
        return os.path.join(self.base, self.name)

    @property
    def data(self) -> str:
        return os.path.join(self.root, "data")

    @property
    def sock(self) -> str:
        return os.path.join(self.root, "sock")

    @property
    def logfile(self) -> str:
        return os.path.join(self.root, "server.log")

    # -- process management -------------------------------------------------
    def _wrap(self, args: list[str]) -> list[str]:
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            return ["runuser", "-u", self.run_as, "--", *args]
        return args

    def _run(self, args: list[str]) -> str:
        r = subprocess.run(self._wrap(args), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{args[0]} failed rc={r.returncode}: {r.stderr.strip()[-2000:]}")
        return r.stdout

    def start(self, fresh: bool = True) -> "PgCluster":
        if fresh and os.path.exists(self.root):
            self.stop(quiet=True)
            shutil.rmtree(self.root)
        os.makedirs(self.sock, exist_ok=True)
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            shutil.chown(self.base, self.run_as)
            shutil.chown(self.root, self.run_as)
            shutil.chown(self.sock, self.run_as)
        if not os.path.exists(os.path.join(self.data, "PG_VERSION")):
            self._run([f"{self.pgbin}/initdb", "-D", self.data, "-U", "postgres",
                       "--auth=trust", "-E", "UTF8", "--no-sync", "--locale=C"])
            conf = {
                "listen_addresses": "''",
                "unix_socket_directories": f"'{self.sock}'",
                "port": str(self.port),
                "fsync": "off",
                "synchronous_commit": "off",
                "full_page_writes": "off",
                "max_connections": str(max(40, self.n_workers * 4 + 10)),
                "shared_buffers": "128MB",
                "autovacuum": "off",          # deterministic: no background lockers
                "jit": "off",
                "log_min_messages": "warning",
            }
            with open(os.path.join(self.data, "postgresql.auto.conf"), "a") as f:
                for k, v in conf.items():
                    f.write(f"{k} = {v}\n")
        self._run([f"{self.pgbin}/pg_ctl", "-D", self.data, "-l", self.logfile, "-w", "-t", "60", "start"])
        self._bootstrap()
        return self

    def stop(self, quiet: bool = False) -> None:
        try:
            self._run([f"{self.pgbin}/pg_ctl", "-D", self.data, "-m", "immediate", "-w", "stop"])
        except Exception:
            if not quiet:
                raise

    # -- connections ----------------------------------------------------------
    def connect(self, dbname: str = "postgres") -> psycopg.Connection:
        return psycopg.connect(host=self.sock, port=self.port, user="postgres",
                               dbname=dbname, autocommit=True)

    def worker_db(self, i: int) -> str:
        return f"w{i}"

    def _bootstrap(self) -> None:
        with self.connect() as c:
            for r in APP_ROLES:
                if not c.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (r,)).fetchone():
                    c.execute(f"CREATE ROLE {r} NOLOGIN NOSUPERUSER NOBYPASSRLS NOCREATEROLE NOCREATEDB")
            for i in range(self.n_workers):
                db = self.worker_db(i)
                if not c.execute("SELECT 1 FROM pg_database WHERE datname=%s", (db,)).fetchone():
                    c.execute(f"CREATE DATABASE {db}")


def wait_ready(cluster: PgCluster, timeout: float = 30.0) -> None:
    t0 = time.time()
    while True:
        try:
            with cluster.connect() as c:
                c.execute("SELECT 1")
                return
        except Exception:
            if time.time() - t0 > timeout:
                raise
            time.sleep(0.2)

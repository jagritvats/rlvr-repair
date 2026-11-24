"""Task plugin registry. The trainer/eval resolve plugins by name only."""
from __future__ import annotations

import importlib

PLUGINS = {
    "pg_rls_migrations": ("tasks.pg_rls_migrations", "PgRlsMigrations"),
}


def get_plugin(name: str, **kwargs):
    if name not in PLUGINS:
        raise KeyError(f"unknown task plugin {name!r}; known: {sorted(PLUGINS)}")
    mod, cls = PLUGINS[name]
    return getattr(importlib.import_module(mod), cls)(**kwargs)


def make_verifier(name: str, n_workers: int, port: int = 5460, cluster_name: str = "train"):
    """Start the plugin's execution backend (only pg_rls_migrations has one so far)."""
    if name == "pg_rls_migrations":
        from tasks.pg_rls_migrations import PgVerifier
        return PgVerifier(n_workers=n_workers, name=cluster_name, port=port).start()
    raise KeyError(name)

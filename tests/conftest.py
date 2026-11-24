import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks.pg_rls_migrations import PgVerifier  # noqa: E402


@pytest.fixture(scope="session")
def verifier():
    v = PgVerifier(n_workers=int(os.environ.get("VERIFIER_WORKERS", "2")), name="pytest", port=5440).start()
    yield v
    v.close()


@pytest.fixture()
def conn(verifier):
    return verifier._conn(0)

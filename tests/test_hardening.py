"""Regression tests for the sandbox + seeding fixes (red-team findings on the verifier)."""
from __future__ import annotations
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "server"))


def _step(env, query):
    from models import NL2SQLAction
    res = env.step(NL2SQLAction(query=query))
    return res[0] if isinstance(res, tuple) else res   # OpenEnv 4-tuple or bare observation


@pytest.fixture
def env():
    from environment import NL2SQLEnvironment
    e = NL2SQLEnvironment(); e.reset(task_name="simple-filter"); return e


def _tables(env):
    return {r[0] for r in env._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


class TestSandbox:
    def test_comment_prefixed_drop_is_blocked(self, env):
        obs = _step(env, "/* x */ DROP TABLE reviews")
        assert "reviews" in _tables(env) and obs.last_error

    def test_cte_prefixed_update_is_blocked(self, env):
        before = env._conn.execute("SELECT COUNT(*) FROM orders WHERE status='delivered'").fetchone()[0]
        obs = _step(env, "WITH x AS (SELECT 1) UPDATE orders SET status='delivered'")
        after = env._conn.execute("SELECT COUNT(*) FROM orders WHERE status='delivered'").fetchone()[0]
        assert before == after and obs.last_error

    def test_attach_cannot_write_files(self, env, tmp_path):
        target = tmp_path / "evil.db"
        obs = _step(env, f"ATTACH DATABASE '{target}' AS evil")
        assert not target.exists() and obs.last_error

    @pytest.mark.parametrize("q", ["VACUUM", "PRAGMA writable_schema=1", "DELETE FROM orders"])
    def test_other_writes_blocked(self, env, q):
        assert _step(env, q).last_error

    def test_legitimate_selects_still_work(self, env):
        obs = _step(env, "WITH t AS (SELECT status, COUNT(*) AS n FROM orders GROUP BY status) "
                         "SELECT status, n, SUM(n) OVER (ORDER BY status) AS running FROM t")
        assert obs.last_error is None and obs.last_result


class TestSeedDeterminism:
    def test_every_environment_instance_gets_identical_data(self):
        from environment import NL2SQLEnvironment
        counts = {NL2SQLEnvironment()._conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
                  for _ in range(5)}
        assert len(counts) == 1

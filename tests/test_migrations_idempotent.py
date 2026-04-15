"""Tests that db schema migrations are idempotent.

Task 27 Phase 1: verify that calling init_db() multiple times on the same
database does not re-run already-applied migrations and does not produce
spurious log output.
"""

import os
import sqlite3
import tempfile
import pytest
from unittest.mock import patch

from src.db.models import init_db, CURRENT_SCHEMA_VERSION
from src.db.migrations import (
    migrate_to_v2, migrate_to_v6, migrate_to_v7,
    migrate_to_v8, migrate_to_v9,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_db() -> tuple[str, sqlite3.Connection]:
    """Return (path, conn) for a fresh temp database."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    conn = init_db(path)
    return path, conn


# ---------------------------------------------------------------------------
# init_db idempotency
# ---------------------------------------------------------------------------

class TestInitDbIdempotent:
    def test_three_calls_no_migration_rerun(self, tmp_path, caplog):
        """init_db called three times must not re-run migrations after the first call."""
        import logging
        db_path = str(tmp_path / "test.db")

        migration_messages = []

        class LogCapture(logging.Handler):
            def emit(self, record):
                if "db_migrations" in record.name or "migration" in record.getMessage().lower():
                    migration_messages.append(record.getMessage())

        handler = LogCapture()
        logging.getLogger().addHandler(handler)
        try:
            conn1 = init_db(db_path)
            count_after_first = len(migration_messages)
            conn1.close()

            conn2 = init_db(db_path)
            count_after_second = len(migration_messages)
            conn2.close()

            conn3 = init_db(db_path)
            count_after_third = len(migration_messages)
            conn3.close()
        finally:
            logging.getLogger().removeHandler(handler)

        assert count_after_first > 0, "First call must have logged something"
        assert count_after_second == count_after_first, (
            f"Second call re-ran migrations: "
            f"before={count_after_first} after={count_after_second}"
        )
        assert count_after_third == count_after_first, (
            f"Third call re-ran migrations: "
            f"before={count_after_first} after={count_after_third}"
        )

    def test_schema_version_after_init(self, tmp_path):
        """After init_db, user_version must equal CURRENT_SCHEMA_VERSION."""
        db_path = str(tmp_path / "test.db")
        conn = init_db(db_path)
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        conn.close()
        assert version == CURRENT_SCHEMA_VERSION, (
            f"Expected version {CURRENT_SCHEMA_VERSION}, got {version}"
        )

    def test_second_call_fast_path(self, tmp_path):
        """Second call returns immediately without touching migrations table."""
        db_path = str(tmp_path / "test.db")

        # First init
        conn1 = init_db(db_path)
        conn1.close()

        # Second init — patch migration functions to verify they're NOT called
        with patch("src.db.migrations.migrate_to_v6") as mock_v6, \
             patch("src.db.migrations.migrate_to_v9") as mock_v9:
            conn2 = init_db(db_path)
            conn2.close()
            mock_v6.assert_not_called()
            mock_v9.assert_not_called()


# ---------------------------------------------------------------------------
# Individual migration idempotency (safety net per task-26 Rule 3)
# ---------------------------------------------------------------------------

class TestIndividualMigrationIdempotent:
    def test_v6_idempotent(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        conn = init_db(db_path)

        # call three times — should be no-ops after the first
        migrate_to_v6(conn)
        migrate_to_v6(conn)
        migrate_to_v6(conn)

        # verify version is still correct
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert version >= 6
        conn.close()

    def test_v9_idempotent(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        conn = init_db(db_path)

        migrate_to_v9(conn)
        migrate_to_v9(conn)
        migrate_to_v9(conn)

        version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert version == CURRENT_SCHEMA_VERSION
        conn.close()

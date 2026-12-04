"""Run the API tests against a REAL PostgreSQL without installing Postgres or Docker.

    uv run --with pgserver python scripts/test_postgres.py

pgserver (pip) ships a self-contained Postgres 16 with the pgvector extension. This script starts a
throw-away server, runs the API tests (test_api, _mood, _notes, _buddy, _auth, _bandit) against it (Phase 2:
the vector search runs inside Postgres with pgvector's <=> operator), and checks that
api/sql/schema.sql builds the same tables (same columns and types) on a fresh DB.
"""

import os
import subprocess
import sys
import tempfile

import pgserver
import sqlalchemy as sa

from stressbuddies.paths import ROOT

COLUMNS_SQL = ("select table_name, column_name, data_type from information_schema.columns "
               "where table_schema='public' order by table_name, ordinal_position")


def main() -> int:
    srv = pgserver.get_server(tempfile.mkdtemp(prefix="sb-pg-"), cleanup_mode="stop")
    url = srv.get_uri().replace("postgresql://", "postgresql+psycopg://", 1)
    print("throw-away postgres:", url)
    result = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "tests/test_api.py",
                             "tests/test_api_mood.py", "tests/test_api_notes.py", "tests/test_api_buddy.py",
                             "tests/test_api_auth.py", "tests/test_api_bandit.py"],
                            cwd=ROOT, env={**os.environ, "TEST_DATABASE_URL": url})

    with sa.create_engine(url, isolation_level="AUTOCOMMIT").connect() as c:
        print(c.execute(sa.text("select version()")).scalar())
        api_cols = c.execute(sa.text(COLUMNS_SQL)).all()
        c.execute(sa.text("drop database if exists ddl_check"))
        c.execute(sa.text("create database ddl_check"))
    with sa.create_engine(sa.engine.make_url(url).set(database="ddl_check")).begin() as c:
        c.exec_driver_sql((ROOT / "api" / "sql" / "schema.sql").read_text())
        ddl_cols = c.execute(sa.text(COLUMNS_SQL)).all()
    print("tables created by the API   :", sorted({t for t, *_ in api_cols}))
    print("tables created by schema.sql:", sorted({t for t, *_ in ddl_cols}))
    if api_cols != ddl_cols:
        print("MISMATCH between SQLAlchemy model and schema.sql")
        return 1
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())

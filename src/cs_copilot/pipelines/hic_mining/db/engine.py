#!/usr/bin/env python
# coding: utf-8
"""
Postgres engine factory and schema initialization for the HIC mining pipeline.

Uses raw SQLAlchemy Core (no ORM), matching
``cs_copilot.tools.databases.chembl_fetcher.SqlChemblFetcher``. Uses the
``postgresql+psycopg`` (v3) driver — required by ``agno.vectordb.pgvector``,
which is a different driver than the repo's existing ``postgresql`` extra
(``psycopg2-binary``, used only by the unrelated ChEMBL SQL fetcher).
"""

import logging
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import URL, Engine, create_engine

from ..config import HicConfig

logger = logging.getLogger(__name__)

_SCHEMA_SQL_PATH = Path(__file__).with_name("schema.sql")


def build_engine(config: HicConfig) -> Engine:
    """Create a SQLAlchemy Engine for the HIC mining Postgres database."""
    config.require_postgres()
    url = URL.create(
        drivername="postgresql+psycopg",
        username=config.pg_user,
        password=config.pg_password,
        host=config.pg_host,
        port=int(config.pg_port),
        database=config.pg_database,
    )
    engine = create_engine(url, pool_pre_ping=True, pool_size=5)
    logger.info(
        f"Created Postgres engine for HIC mining: {config.pg_host}:{config.pg_port}/{config.pg_database}"
    )
    return engine


def postgres_dsn(config: HicConfig) -> str:
    """Return a ``postgresql+psycopg://`` DSN string, e.g. for Agno's PgVector(db_url=...)."""
    config.require_postgres()
    url = URL.create(
        drivername="postgresql+psycopg",
        username=config.pg_user,
        password=config.pg_password,
        host=config.pg_host,
        port=int(config.pg_port),
        database=config.pg_database,
    )
    return url.render_as_string(hide_password=False)


def init_schema(engine: Engine) -> None:
    """Apply schema.sql idempotently (CREATE TABLE/INDEX IF NOT EXISTS)."""
    ddl = _SCHEMA_SQL_PATH.read_text()
    statements = [stmt.strip() for stmt in ddl.split(";") if stmt.strip()]
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))
    logger.info("HIC mining schema initialized")

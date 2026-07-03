#!/usr/bin/env python
# coding: utf-8
"""
Idempotent read/write operations for the HIC mining Postgres tables.

Raw parametrized SQL via SQLAlchemy Core (``sqlalchemy.text()``), short-lived
``with engine.connect()`` blocks — matches
``cs_copilot.tools.databases.chembl_fetcher.SqlChemblFetcher``. No ORM.
"""

import json
import logging
from typing import Any, Dict, Iterable, List, Optional, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Engine

from ..schemas import HICMeasurement, PlabdabEntry, SourceId

logger = logging.getLogger(__name__)

PROCESSING_STATUSES = (
    "pending",
    "resolved",
    "fetched",
    "no_fulltext",
    "classified",
    "irrelevant",
    "extracted",
    "failed",
)

JOB_STATUSES = ("running", "completed", "failed")


def canonical_source_url(source: SourceId) -> Optional[str]:
    """Best clickable link for a resolved source paper.

    Preference order: DOI (most stable, works for any DOI-registering
    source) > PubMed > PMC > the open-access PDF location we resolved
    during fetch, if nothing else is available.
    """
    if source.doi:
        return f"https://doi.org/{source.doi}"
    if source.pmid:
        return f"https://pubmed.ncbi.nlm.nih.gov/{source.pmid}/"
    if source.pmcid:
        return f"https://www.ncbi.nlm.nih.gov/pmc/articles/{source.pmcid}/"
    return source.pdf_url


class HicRepository:
    """Postgres access layer for documents/nanobodies/hic_measurements/processing_state."""

    def __init__(self, engine: Engine):
        self._engine = engine

    # -- processing_state -------------------------------------------------

    def seed_processing_state(self, plabdab_ids: Iterable[str]) -> int:
        """Insert 'pending' rows for entries not already tracked. Idempotent."""
        ids = list(dict.fromkeys(plabdab_ids))
        if not ids:
            return 0
        with self._engine.begin() as conn:
            result = conn.execute(
                text(
                    """
                    INSERT INTO processing_state (plabdab_id, status)
                    SELECT unnest(CAST(:ids AS text[])), 'pending'
                    ON CONFLICT (plabdab_id) DO NOTHING
                    """
                ),
                {"ids": ids},
            )
            return result.rowcount or 0

    def get_status(self, plabdab_id: str) -> Optional[str]:
        with self._engine.connect() as conn:
            row = conn.execute(
                text("SELECT status FROM processing_state WHERE plabdab_id = :id"),
                {"id": plabdab_id},
            ).fetchone()
            return row[0] if row else None

    def set_status(
        self,
        plabdab_id: str,
        status: str,
        *,
        error: Optional[str] = None,
        document_id: Optional[int] = None,
        increment_attempts: bool = False,
    ) -> None:
        if status not in PROCESSING_STATUSES:
            raise ValueError(f"Invalid processing_state status: {status!r}")
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO processing_state (plabdab_id, status, error, document_id, attempts, updated_at)
                    VALUES (:id, :status, :error, :document_id, CASE WHEN :increment THEN 1 ELSE 0 END, now())
                    ON CONFLICT (plabdab_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        error = EXCLUDED.error,
                        document_id = COALESCE(EXCLUDED.document_id, processing_state.document_id),
                        attempts = processing_state.attempts + CASE WHEN :increment THEN 1 ELSE 0 END,
                        updated_at = now()
                    """
                ),
                {
                    "id": plabdab_id,
                    "status": status,
                    "error": error,
                    "document_id": document_id,
                    "increment": increment_attempts,
                },
            )

    def get_pending(
        self,
        statuses: Sequence[str],
        limit: Optional[int] = None,
        *,
        source_type: Optional[str] = None,
    ) -> List[str]:
        """Return plabdab_ids currently in one of the given statuses, oldest-updated first.

        If ``source_type`` is given, entries still at status='pending' (source
        type not yet known) are always included, plus entries whose resolved
        document.source_type matches — entries resolved to a *different*
        source_type are excluded.
        """
        if source_type is None:
            query = "SELECT plabdab_id FROM processing_state WHERE status = ANY(CAST(:statuses AS text[])) ORDER BY updated_at ASC"
            params = {"statuses": list(statuses)}
        else:
            query = """
                SELECT ps.plabdab_id FROM processing_state ps
                LEFT JOIN documents d ON d.document_id = ps.document_id
                WHERE ps.status = ANY(CAST(:statuses AS text[]))
                  AND (ps.status = 'pending' OR d.source_type = :source_type)
                ORDER BY ps.updated_at ASC
            """
            params = {"statuses": list(statuses), "source_type": source_type}
        if limit is not None:
            query += " LIMIT :limit"
            params["limit"] = limit
        with self._engine.connect() as conn:
            rows = conn.execute(text(query), params).fetchall()
            return [row[0] for row in rows]

    def status_counts(self) -> dict:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text("SELECT status, COUNT(*) FROM processing_state GROUP BY status")
            ).fetchall()
            return {row[0]: row[1] for row in rows}

    # -- documents ----------------------------------------------------------

    def upsert_document(
        self, source: SourceId, *, oa_status: str = None, fetched_path: str = None
    ) -> int:
        source_id = f"{source.source_type}:{source.value}"
        with self._engine.begin() as conn:
            row = conn.execute(
                text(
                    """
                    INSERT INTO documents
                        (source_id, source_type, doi, pmid, pmcid, oa_status, fetched_path, source_url, retrieved_at, updated_at)
                    VALUES
                        (:source_id, :source_type, :doi, :pmid, :pmcid, :oa_status, :fetched_path, :source_url, now(), now())
                    ON CONFLICT (source_id) DO UPDATE SET
                        oa_status = COALESCE(EXCLUDED.oa_status, documents.oa_status),
                        fetched_path = COALESCE(EXCLUDED.fetched_path, documents.fetched_path),
                        source_url = COALESCE(EXCLUDED.source_url, documents.source_url),
                        retrieved_at = CASE WHEN EXCLUDED.fetched_path IS NOT NULL THEN now() ELSE documents.retrieved_at END,
                        updated_at = now()
                    RETURNING document_id
                    """
                ),
                {
                    "source_id": source_id,
                    "source_type": source.source_type,
                    "doi": source.doi,
                    "pmid": source.pmid,
                    "pmcid": source.pmcid,
                    "oa_status": oa_status or source.oa_status,
                    "fetched_path": fetched_path,
                    "source_url": canonical_source_url(source),
                },
            ).fetchone()
            return row[0]

    # -- nanobodies -----------------------------------------------------------

    def upsert_nanobody(self, entry: PlabdabEntry, *, document_id: Optional[int] = None) -> int:
        with self._engine.begin() as conn:
            row = conn.execute(
                text(
                    """
                    INSERT INTO nanobodies (plabdab_id, name, sequence, chain_type, document_id)
                    VALUES (:plabdab_id, :name, :sequence, :chain_type, :document_id)
                    ON CONFLICT (plabdab_id) DO UPDATE SET
                        document_id = COALESCE(EXCLUDED.document_id, nanobodies.document_id)
                    RETURNING nanobody_id
                    """
                ),
                {
                    "plabdab_id": entry.plabdab_id,
                    "name": entry.definition or entry.plabdab_id,
                    "sequence": entry.sequence,
                    "chain_type": entry.chain_type,
                    "document_id": document_id,
                },
            ).fetchone()
            return row[0]

    # -- hic_measurements --------------------------------------------------------

    def upsert_measurements(
        self,
        measurements: List[HICMeasurement],
        *,
        nanobody_id: int,
        document_id: int,
        model_id: str,
        prompt_version: str,
    ) -> int:
        if not measurements:
            return 0
        inserted = 0
        with self._engine.begin() as conn:
            for m in measurements:
                result = conn.execute(
                    text(
                        """
                        INSERT INTO hic_measurements
                            (nanobody_id, document_id, nanobody_name, nanobody_sequence,
                             retention_time, retention_time_unit, retention_volume, retention_volume_unit,
                             hic_score, hic_score_unit, column_type, salt_type,
                             salt_concentration, salt_concentration_unit, ph, gradient,
                             source_snippet, location, confidence, raw_extraction,
                             model_id, prompt_version, extracted_at)
                        VALUES
                            (:nanobody_id, :document_id, :nanobody_name, :nanobody_sequence,
                             :retention_time, :retention_time_unit, :retention_volume, :retention_volume_unit,
                             :hic_score, :hic_score_unit, :column_type, :salt_type,
                             :salt_concentration, :salt_concentration_unit, :ph, :gradient,
                             :source_snippet, :location, :confidence, :raw_extraction,
                             :model_id, :prompt_version, now())
                        ON CONFLICT (nanobody_id, document_id, retention_time, retention_volume, hic_score, column_type)
                        DO UPDATE SET
                            confidence = EXCLUDED.confidence,
                            raw_extraction = EXCLUDED.raw_extraction,
                            extracted_at = now()
                        """
                    ),
                    {
                        "nanobody_id": nanobody_id,
                        "document_id": document_id,
                        "nanobody_name": m.nanobody_name,
                        "nanobody_sequence": m.nanobody_sequence,
                        "retention_time": m.retention_time,
                        "retention_time_unit": m.retention_time_unit,
                        "retention_volume": m.retention_volume,
                        "retention_volume_unit": m.retention_volume_unit,
                        "hic_score": m.hic_score,
                        "hic_score_unit": m.hic_score_unit,
                        "column_type": m.column_type,
                        "salt_type": m.salt_type,
                        "salt_concentration": m.salt_concentration,
                        "salt_concentration_unit": m.salt_concentration_unit,
                        "ph": m.ph,
                        "gradient": m.gradient,
                        "source_snippet": m.source_snippet,
                        "location": m.location,
                        "confidence": m.confidence,
                        "raw_extraction": json.dumps(m.model_dump()),
                        "model_id": model_id,
                        "prompt_version": prompt_version,
                    },
                )
                inserted += result.rowcount or 0
        return inserted

    # -- read queries (chat toolkit) -----------------------------------------

    def find_measurements(
        self,
        *,
        nanobody_name: Optional[str] = None,
        plabdab_id: Optional[str] = None,
        chain_type: Optional[str] = None,
        min_confidence: float = 0.0,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Search hic_measurements, optionally filtered by nanobody name/plabdab_id/chain_type."""
        clauses = ["m.confidence >= :min_confidence"]
        params: Dict[str, Any] = {"min_confidence": min_confidence, "limit": limit}

        if nanobody_name:
            clauses.append("(m.nanobody_name ILIKE :name OR n.name ILIKE :name)")
            params["name"] = f"%{nanobody_name}%"
        if plabdab_id:
            clauses.append("n.plabdab_id = :plabdab_id")
            params["plabdab_id"] = plabdab_id
        if chain_type:
            clauses.append("n.chain_type = :chain_type")
            params["chain_type"] = chain_type

        query = f"""
            SELECT m.*, n.plabdab_id, n.name AS nanobody_display_name, n.chain_type,
                   d.source_url, d.doi
            FROM hic_measurements m
            JOIN nanobodies n ON n.nanobody_id = m.nanobody_id
            LEFT JOIN documents d ON d.document_id = m.document_id
            WHERE {" AND ".join(clauses)}
            ORDER BY m.extracted_at DESC
            LIMIT :limit
        """
        with self._engine.connect() as conn:
            rows = conn.execute(text(query), params).mappings().fetchall()
            return [dict(row) for row in rows]

    def list_reference_documents(
        self,
        *,
        nanobody_name: Optional[str] = None,
        plabdab_id: Optional[str] = None,
        chain_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Distinct source documents backing actual extracted hic_measurements,
        for building a references list — same filters as find_measurements,
        but deduplicated to one row per paper (a paper can back several
        measurements/nanobodies)."""
        clauses = ["TRUE"]
        params: Dict[str, Any] = {}

        if nanobody_name:
            clauses.append("(m.nanobody_name ILIKE :name OR n.name ILIKE :name)")
            params["name"] = f"%{nanobody_name}%"
        if plabdab_id:
            clauses.append("n.plabdab_id = :plabdab_id")
            params["plabdab_id"] = plabdab_id
        if chain_type:
            clauses.append("n.chain_type = :chain_type")
            params["chain_type"] = chain_type

        query = f"""
            SELECT DISTINCT d.document_id, d.source_url, d.doi, d.source_type, d.oa_status,
                   n.plabdab_id, n.name AS nanobody_display_name, n.chain_type
            FROM hic_measurements m
            JOIN nanobodies n ON n.nanobody_id = m.nanobody_id
            JOIN documents d ON d.document_id = m.document_id
            WHERE {" AND ".join(clauses)}
            ORDER BY n.plabdab_id
        """
        with self._engine.connect() as conn:
            rows = conn.execute(text(query), params).mappings().fetchall()
            return [dict(row) for row in rows]

    def list_processed_papers(
        self,
        *,
        status: Optional[str] = None,
        chain_type: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Every resolved paper and its link, regardless of extraction
        outcome — unlike find_measurements/list_reference_documents, this
        includes entries still 'fetched'/'classified'/'no_fulltext'/
        'irrelevant'/'failed', not just ones with actual hic_measurements
        rows. Most-recently-updated first.
        """
        clauses = ["d.document_id IS NOT NULL"]
        params: Dict[str, Any] = {"limit": limit}

        if status:
            if status not in PROCESSING_STATUSES:
                raise ValueError(f"Invalid processing_state status: {status!r}")
            clauses.append("ps.status = :status")
            params["status"] = status
        if chain_type:
            clauses.append("n.chain_type = :chain_type")
            params["chain_type"] = chain_type

        query = f"""
            SELECT ps.plabdab_id, ps.status, ps.error, ps.updated_at,
                   d.document_id, d.source_url, d.doi, d.source_type, d.oa_status,
                   n.name AS nanobody_display_name, n.chain_type
            FROM processing_state ps
            JOIN documents d ON d.document_id = ps.document_id
            LEFT JOIN nanobodies n ON n.plabdab_id = ps.plabdab_id
            WHERE {" AND ".join(clauses)}
            ORDER BY ps.updated_at DESC
            LIMIT :limit
        """
        with self._engine.connect() as conn:
            rows = conn.execute(text(query), params).mappings().fetchall()
            return [dict(row) for row in rows]

    def get_nanobody(self, plabdab_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a nanobody plus its linked document info, if known."""
        query = """
            SELECT n.*, d.source_id, d.source_type, d.doi, d.pmid, d.pmcid, d.oa_status, d.source_url
            FROM nanobodies n
            LEFT JOIN documents d ON d.document_id = n.document_id
            WHERE n.plabdab_id = :plabdab_id
        """
        with self._engine.connect() as conn:
            row = conn.execute(text(query), {"plabdab_id": plabdab_id}).mappings().fetchone()
            return dict(row) if row else None

    # -- hic_mining_jobs (chat-triggered batch runs) -------------------------

    def create_job(
        self, job_id: str, *, pid: Optional[int], args: Dict[str, Any], log_path: str
    ) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO hic_mining_jobs (job_id, pid, status, args, log_path)
                    VALUES (:job_id, :pid, 'running', :args, :log_path)
                    """
                ),
                {"job_id": job_id, "pid": pid, "args": json.dumps(args), "log_path": log_path},
            )

    def update_job_status(self, job_id: str, status: str, *, error: Optional[str] = None) -> None:
        if status not in JOB_STATUSES:
            raise ValueError(f"Invalid hic_mining_jobs status: {status!r}")
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE hic_mining_jobs
                    SET status = :status,
                        error = :error,
                        finished_at = CASE WHEN :status != 'running' THEN now() ELSE finished_at END
                    WHERE job_id = :job_id
                    """
                ),
                {"job_id": job_id, "status": status, "error": error},
            )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._engine.connect() as conn:
            row = (
                conn.execute(
                    text("SELECT * FROM hic_mining_jobs WHERE job_id = :job_id"), {"job_id": job_id}
                )
                .mappings()
                .fetchone()
            )
            return dict(row) if row else None

    def get_running_job(self) -> Optional[Dict[str, Any]]:
        """Return the most recently started job still marked 'running', if any."""
        with self._engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        "SELECT * FROM hic_mining_jobs WHERE status = 'running' "
                        "ORDER BY started_at DESC LIMIT 1"
                    )
                )
                .mappings()
                .fetchone()
            )
            return dict(row) if row else None

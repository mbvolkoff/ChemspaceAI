#!/usr/bin/env python
# coding: utf-8
"""
Online BLAST search toolkit: any CSV of sequences vs public databases (NCBI qblast).

Runs each sequence in an input CSV through NCBI's online blastp/blastn service to
look for similar public sequences. Batches are submitted concurrently
(``max_workers`` at a time) and cached as raw XML to a local ``workdir``, so
re-running the tool skips batches that already completed.

This is a slow remote step (NCBI queueing can take minutes); do not retry by
hand or invent results while a batch is pending.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from agno.tools.toolkit import Toolkit

from cs_copilot.storage import S3
from cs_copilot.tools.features.desc1d_sequence import (
    detect_sequence_column,
    detect_sequence_id_column,
    normalize_sequence,
)
from cs_copilot.tools.io.session_memory import (
    register_session_object,
    update_state_targets,
)

logger = logging.getLogger(__name__)

DEFAULT_PROGRAM = "blastp"
DEFAULT_DATABASE = "nr"  # or "swissprot" for UniProtKB/Swiss-Prot only
DEFAULT_EXPECT = 0.001
DEFAULT_HITLIST_SIZE = 5
DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_WORKERS = 3

_HIT_COLUMNS = [
    "query_ID",
    "hit_id",
    "hit_def",
    "evalue",
    "identity_%",
    "score",
    "align_len",
    "gaps",
]


class BlastSearchError(Exception):
    """Exception raised for BLAST-search related errors."""


def _read_csv(path: str) -> pd.DataFrame:
    with S3.open(path, "r") as handle:
        return pd.read_csv(handle)


def _write_csv(df: pd.DataFrame, path: str) -> str:
    with S3.open(path, "w") as handle:
        df.to_csv(handle, index=False)
    return S3.path(path)


def _default_output_path(input_csv: str) -> str:
    stem = Path(str(input_csv)).stem or "blast"
    return f"blast/online/{stem}_blast_results.csv"


def _as_local_workdir(workdir: Optional[str]) -> Path:
    """Resolve (and create) a local cache directory for raw BLAST XML.

    Mirrors the desc1d ISIDASeq toolkit: many small sidecar files are cached
    per-batch, which does not map cleanly onto S3, so a local directory is
    required.
    """
    resolved = workdir or S3.path("blast/online/cache")
    if str(resolved).startswith("s3://"):
        raise BlastSearchError(
            "BLAST XML caching writes one file per batch and cannot write "
            "directly to S3. Provide a local workdir."
        )
    path = Path(resolved).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _make_batches(df: pd.DataFrame, batch_size: int) -> List[pd.DataFrame]:
    if batch_size <= 0:
        raise BlastSearchError(f"batch_size must be a positive integer, got {batch_size!r}")
    return [df.iloc[i : i + batch_size] for i in range(0, len(df), batch_size)]


def _batch_path(workdir: Path, batch_num: int) -> Path:
    return workdir / f"batch_{batch_num:02d}.xml"


def _run_batch(
    batch_num: int,
    batch: pd.DataFrame,
    id_column: str,
    sequence_column: str,
    workdir: Path,
    *,
    program: str,
    database: str,
    expect: float,
    hitlist_size: int,
) -> Tuple[int, Path, str]:
    """Submit one batch to NCBI qblast and cache the raw XML. Skips if cached."""
    out_path = _batch_path(workdir, batch_num)
    if out_path.exists():
        return batch_num, out_path, "skipped"

    from Bio.Blast import NCBIWWW  # deferred: network dependency only needed here

    fasta = "".join(
        f">query_{row[id_column]}\n{normalize_sequence(row[sequence_column])}\n"
        for _, row in batch.iterrows()
    )
    result_handle = NCBIWWW.qblast(
        program,
        database,
        fasta,
        expect=expect,
        hitlist_size=hitlist_size,
        format_type="XML",
    )
    try:
        out_path.write_text(result_handle.read())
    finally:
        result_handle.close()
    return batch_num, out_path, "submitted"


def _submit_batches(
    batches: List[pd.DataFrame],
    id_column: str,
    sequence_column: str,
    workdir: Path,
    *,
    program: str,
    database: str,
    expect: float,
    hitlist_size: int,
    max_workers: int,
) -> Dict[str, int]:
    pending = [
        (i, batch)
        for i, batch in enumerate(batches, 1)
        if not _batch_path(workdir, i).exists()
    ]
    cached = len(batches) - len(pending)
    logger.info(
        "BLAST: %d batch(es) already cached, %d to submit (%d workers)",
        cached,
        len(pending),
        max_workers,
    )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _run_batch,
                batch_num,
                batch,
                id_column,
                sequence_column,
                workdir,
                program=program,
                database=database,
                expect=expect,
                hitlist_size=hitlist_size,
            ): batch_num
            for batch_num, batch in pending
        }
        for future in as_completed(futures):
            batch_num, out_path, status = future.result()
            logger.info("BLAST batch %d/%d: %s -> %s", batch_num, len(batches), status, out_path)

    return {"cached": cached, "submitted": len(pending)}


def _parse_results(workdir: Path, num_batches: int) -> pd.DataFrame:
    """Parse all cached batch XML files into a flat hit table."""
    from Bio.Blast import NCBIXML  # deferred: same as _run_batch

    records: List[Dict[str, Any]] = []
    for batch_num in range(1, num_batches + 1):
        xml_path = _batch_path(workdir, batch_num)
        if not xml_path.exists():
            continue
        with open(xml_path) as handle:
            for blast_record in NCBIXML.parse(handle):
                query_id = blast_record.query
                if not blast_record.alignments:
                    records.append(
                        {
                            "query_ID": query_id,
                            "hit_id": None,
                            "hit_def": None,
                            "evalue": None,
                            "identity_%": None,
                            "score": None,
                            "align_len": None,
                            "gaps": None,
                        }
                    )
                    continue
                for alignment in blast_record.alignments:
                    hsp = alignment.hsps[0]
                    identity_pct = round(hsp.identities / hsp.align_length * 100, 2)
                    records.append(
                        {
                            "query_ID": query_id,
                            "hit_id": alignment.hit_id,
                            "hit_def": alignment.hit_def,
                            "evalue": hsp.expect,
                            "identity_%": identity_pct,
                            "score": hsp.score,
                            "align_len": hsp.align_length,
                            "gaps": hsp.gaps,
                        }
                    )
    return pd.DataFrame(records, columns=_HIT_COLUMNS)


class BlastSearchToolkit(Toolkit):
    """
    Online BLAST search: any CSV of sequences vs public databases (NCBI qblast).

    Runs each sequence in an input CSV through NCBI's online blastp/blastn
    service to find similar public sequences. Batches are submitted
    concurrently and their raw XML is cached to a local workdir, so re-running
    on the same input skips batches that already completed.
    """

    def __init__(self) -> None:
        super().__init__("blast_search")
        self.register(self.blast_search_sequences)

    @staticmethod
    def _resolve_input_csv(
        input_csv: Optional[str],
        agent: Optional[Any],
        session_state: Optional[Dict[str, Any]],
    ) -> str:
        """Return an explicit input CSV, or fall back to the sequence table the
        upstream bioinformatics step published in shared session state."""
        if input_csv:
            return input_csv
        for state in update_state_targets(agent, session_state):
            paths = state.get("data_file_paths") or {}
            fallback = paths.get("dataset_path") or paths.get("clean_dataset_path")
            if fallback:
                logger.info("BLAST: using session-state sequence table %s", fallback)
                return fallback
        raise BlastSearchError(
            "No input_csv provided and no upstream sequence table found in "
            "session state (data_file_paths['dataset_path']). Pass input_csv "
            "explicitly."
        )

    def blast_search_sequences(
        self,
        input_csv: Optional[str] = None,
        id_column: Optional[str] = None,
        sequence_column: Optional[str] = None,
        output_csv: Optional[str] = None,
        program: str = DEFAULT_PROGRAM,
        database: str = DEFAULT_DATABASE,
        expect: float = DEFAULT_EXPECT,
        hitlist_size: int = DEFAULT_HITLIST_SIZE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_workers: int = DEFAULT_MAX_WORKERS,
        workdir: Optional[str] = None,
        max_sequences: Optional[int] = None,
        agent: Optional[Any] = None,
        session_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Search an input CSV of sequences against NCBI public databases via BLAST.

        Args:
            input_csv: Path (local or S3) to a CSV with an id column and a
                sequence column. When omitted, falls back to the sequence
                table the upstream bioinformatics step published in shared
                session state (``data_file_paths["dataset_path"]``).
            id_column: Column with a unique sequence identifier; auto-detected
                (``ID``, ``sequence_id``, ...) when omitted.
            sequence_column: Column with the amino-acid/nucleotide sequence;
                auto-detected (``VHH sequence``, ``sequence``, ...) when
                omitted.
            output_csv: Where to write the hit table; defaults next to the
                input under ``blast/online/``.
            program: NCBI BLAST program, e.g. ``blastp`` (protein) or
                ``blastn`` (nucleotide).
            database: NCBI database to search, e.g. ``nr`` or ``swissprot``.
            expect: E-value threshold.
            hitlist_size: Max hits returned per query.
            batch_size: Sequences per remote qblast submission.
            max_workers: Concurrent qblast submissions.
            workdir: Local directory for cached raw BLAST XML (must be local,
                not S3); re-running skips batches whose XML is already
                cached.
            max_sequences: Optional cap on how many input rows to search.
            agent: Owning agent, auto-injected by Agno; used to publish the
                hit table into shared session state for downstream agents.
            session_state: Shared session state auto-injected by Agno.

        Returns:
            A dict with ``output_csv``, query/hit counts, and batch-cache
            stats. Queries with no hit have ``hit_id=None`` rows in the
            output table rather than being dropped. The ``file`` key mirrors
            ``output_csv`` so the UI download convention applies, and the hit
            table is registered in session state under
            ``data_file_paths["blast_results_path"]``.
        """
        started_at = time.monotonic()
        input_csv = self._resolve_input_csv(input_csv, agent, session_state)
        df = _read_csv(input_csv)
        if max_sequences is not None:
            df = df.head(int(max_sequences))
        if df.empty:
            raise BlastSearchError(f"No input sequences found in {input_csv}.")

        resolved_id = id_column or detect_sequence_id_column(df)
        resolved_sequence = sequence_column or detect_sequence_column(df)
        for column in (resolved_id, resolved_sequence):
            if column not in df.columns:
                raise BlastSearchError(
                    f"Column '{column}' not found in {input_csv}. "
                    f"Available columns: {df.columns.tolist()}"
                )

        resolved_workdir = _as_local_workdir(workdir)
        batches = _make_batches(df, batch_size)
        batch_stats = _submit_batches(
            batches,
            resolved_id,
            resolved_sequence,
            resolved_workdir,
            program=program,
            database=database,
            expect=expect,
            hitlist_size=hitlist_size,
            max_workers=max_workers,
        )

        results = _parse_results(resolved_workdir, len(batches))
        results = results.sort_values(
            ["query_ID", "identity_%"], ascending=[True, False]
        ).reset_index(drop=True)

        resolved_output = output_csv or _default_output_path(input_csv)
        output_path = _write_csv(results, resolved_output)

        no_hit_queries = int(results["hit_id"].isna().sum()) if not results.empty else 0
        total_hits = int(len(results) - no_hit_queries)

        # Publish the hit table into shared session state so downstream agents
        # can discover it without the path being copied by hand, matching the
        # ChEMBL/HIC toolkits' convention.
        for state in update_state_targets(agent, session_state):
            state.setdefault("data_file_paths", {})
            state["data_file_paths"]["blast_results_path"] = output_path
            register_session_object(
                state,
                "dataset",
                {
                    "dataset_path": output_path,
                    "input_csv": input_csv,
                    "program": program,
                    "database": database,
                    "total_hits": total_hits,
                    "queries_with_no_hit": no_hit_queries,
                    "kind": "blast_hits",
                },
                label="BLAST homology hits",
                source_agent="bioinformatics",
                source_tool="blast_search_sequences",
            )

        return {
            "file": output_path,
            "output_csv": output_path,
            "program": program,
            "database": database,
            "rows_in": int(len(df)),
            "num_batches": len(batches),
            "batches_cached": batch_stats["cached"],
            "batches_submitted": batch_stats["submitted"],
            "total_hits": total_hits,
            "queries_with_no_hit": no_hit_queries,
            "duration_seconds": round(time.monotonic() - started_at, 3),
        }


def blast_search_sequences(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return BlastSearchToolkit().blast_search_sequences(*args, **kwargs)

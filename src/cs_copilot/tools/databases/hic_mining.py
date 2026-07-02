#!/usr/bin/env python
# coding: utf-8
"""
Chat-facing toolkit for the HIC mining pipeline (src/cs_copilot/pipelines/hic_mining/).

Read queries hit Postgres directly and are fast/safe to run synchronously.
``trigger_hic_mining_run`` spawns the existing CLI (``cscopilot-hic-mine``)
as a detached subprocess (mining makes real LLM + OpenAlex/Unpaywall/Europe
PMC calls and can run for minutes) rather than running the Agno Workflow
in-process. By default it returns immediately with a job_id; pass
``wait=True`` to block the chat turn until the run finishes instead, for
callers who'd rather wait once than poll ``get_hic_mining_job_status``
repeatedly.
"""

import logging
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from agno.tools.toolkit import Toolkit

from cs_copilot.pipelines.hic_mining.config import HicConfig, HicConfigError
from cs_copilot.pipelines.hic_mining.db.engine import build_engine, init_schema
from cs_copilot.pipelines.hic_mining.db.repository import HicRepository
from cs_copilot.tools.io.report_export import save_markdown_report

logger = logging.getLogger(__name__)

_DEFAULT_MAX_WAIT_SECONDS = 1800  # 30 minutes — safety cap for wait=True
_POLL_INTERVAL_SECONDS = 5.0


def _jsonable(value: Any) -> Any:
    """Recursively convert datetimes to ISO strings so tool results are JSON-safe."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _render_references_markdown(docs: List[Dict[str, Any]]) -> str:
    """Render distinct source-document rows (from list_reference_documents)
    as a Markdown table of clickable references, grouped by paper."""
    lines = [
        "# HIC Mining — Paper References",
        "",
        f"{len(docs)} paper(s) behind mined HIC/developability measurements.",
        "",
        "| Nanobody | PLAbDab ID | Chain Type | DOI | OA Status | Link |",
        "|---|---|---|---|---|---|",
    ]
    for d in docs:
        name = (d.get("nanobody_display_name") or "").replace("|", "\\|")
        plabdab_id = d.get("plabdab_id") or ""
        chain_type = d.get("chain_type") or ""
        doi = d.get("doi") or ""
        oa_status = d.get("oa_status") or ""
        url = d.get("source_url")
        link = f"[{url}]({url})" if url else "_no link available_"
        lines.append(f"| {name} | {plabdab_id} | {chain_type} | {doi} | {oa_status} | {link} |")
    return "\n".join(lines) + "\n"


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists but is owned by someone else — still "alive".
        return True
    return True


def _tail_log_error(log_path: Optional[str], *, max_lines: int = 15) -> Optional[str]:
    """Return the last few lines of a crashed job's log, if available.

    Surfaces the real reason a job died (e.g. a traceback's final line)
    instead of the generic "process no longer running" message, so the
    chat agent can report something actionable.
    """
    if not log_path:
        return None
    try:
        with open(log_path, "r", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return None
    if not lines:
        return None
    return "".join(lines[-max_lines:]).strip() or None


_COMPLETION_MARKER = "Final status counts:"


def _log_indicates_completion(log_path: Optional[str]) -> bool:
    """Return True if the CLI's own end-of-run summary line is present.

    Distinguishes "the batch finished running" from "the process crashed
    mid-run" — cli.py's main() always logs this line right before exiting
    once it has processed every entry in the run, regardless of whether some
    individual PLAbDab entries ended up in a per-entry 'failed'/'no_fulltext'
    state (that's expected/normal pipeline behavior, not a job-level crash).
    A dead pid with no such line means the process genuinely died mid-run
    (unhandled exception, killed, OOM, etc).
    """
    if not log_path:
        return False
    try:
        with open(log_path, "r", errors="replace") as f:
            content = f.read()
    except OSError:
        return False
    return _COMPLETION_MARKER in content


_JOB_CMDLINE_MARKER = "cs_copilot.pipelines.hic_mining.cli"


def _hic_mining_process_alive(pid: Optional[int]) -> bool:
    """Return True only if pid is alive AND still running our mining CLI.

    A plain os.kill(pid, 0) liveness check is unreliable here: the process
    that started this pid and the process later checking on it are different
    Agent turns, potentially far apart in time — if the mining subprocess
    has since exited, the OS is free to reuse that pid for something
    unrelated, and a bare liveness check would wrongly report the job as
    still running. Cross-checking /proc/<pid>/cmdline against a marker
    unique to this CLI closes that gap on Linux (the only platform these
    containers run on).
    """
    if not _pid_alive(pid):
        return False
    try:
        cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", errors="replace")
    except OSError:
        # /proc unavailable (non-Linux) — fall back to the plain liveness check.
        return True
    return _JOB_CMDLINE_MARKER in cmdline


def _classify_dead_job(repo: HicRepository, job: Dict[str, Any]) -> Dict[str, Any]:
    """A job whose process is no longer running is either 'completed'
    (finished normally) or genuinely 'failed' (crashed mid-run) — see
    _log_indicates_completion. Updates the DB record and returns the
    refreshed job dict. Shared by get_hic_mining_job_status and
    trigger_hic_mining_run(wait=True) so both classify dead jobs identically.
    """
    job_id = job["job_id"]
    if _log_indicates_completion(job.get("log_path")):
        repo.update_job_status(job_id, "completed")
    else:
        error = (
            _tail_log_error(job.get("log_path")) or "process no longer running (crashed or killed)"
        )
        repo.update_job_status(job_id, "failed", error=error)
    return repo.get_job(job_id)


class HicDataToolkit(Toolkit):
    """Query mined HIC/developability data and trigger/monitor mining runs."""

    def __init__(self) -> None:
        super().__init__("hic_data_toolkit")
        self.register(self.query_hic_measurements)
        self.register(self.get_nanobody_info)
        self.register(self.get_pipeline_status)
        self.register(self.list_processed_papers)
        self.register(self.trigger_hic_mining_run)
        self.register(self.get_hic_mining_job_status)
        self.register(self.export_references)

    def _repo(self) -> HicRepository:
        config = HicConfig.from_env()
        config.require_postgres()
        engine = build_engine(config)
        init_schema(engine)
        return HicRepository(engine)

    def query_hic_measurements(
        self,
        nanobody_name: Optional[str] = None,
        plabdab_id: Optional[str] = None,
        chain_type: Optional[str] = None,
        min_confidence: float = 0.0,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Search mined HIC/developability measurements by nanobody name, PLAbDab id, or chain type.

        Args:
            nanobody_name: partial, case-insensitive match against the
                nanobody's name.
            plabdab_id: exact PLAbDab-nano id (e.g. "QGY73589").
            chain_type: restrict to one chain type, one of "VHH", "VNAR",
                "VHH/sdAb" (matches PLAbDab-nano's own type column).
            min_confidence: only return measurements at or above this
                extraction confidence (0-1).
            limit: max rows to return.

        Each returned measurement includes a source_url field (a clickable
        link to the paper it came from — doi.org/PubMed/PMC, or the raw OA
        PDF link if no identifier resolved). Always show this to the user
        alongside the extracted values so they can verify the source.
        """
        try:
            repo = self._repo()
            rows = repo.find_measurements(
                nanobody_name=nanobody_name,
                plabdab_id=plabdab_id,
                chain_type=chain_type,
                min_confidence=min_confidence,
                limit=limit,
            )
            return {"measurements": [_jsonable(r) for r in rows], "count": len(rows)}
        except HicConfigError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - surface as a chat-visible error, not a crash
            logger.exception("query_hic_measurements failed")
            return {"error": f"Query failed: {exc}"}

    def get_nanobody_info(self, plabdab_id: str) -> Dict[str, Any]:
        """Fetch a nanobody's stored info (sequence, chain type) and its linked source document.

        Includes a source_url field (clickable link to the paper) — always
        show this to the user alongside the nanobody info.
        """
        try:
            repo = self._repo()
            nanobody = repo.get_nanobody(plabdab_id)
            if nanobody is None:
                return {"error": f"No nanobody found for plabdab_id={plabdab_id!r}"}
            return {"nanobody": _jsonable(nanobody)}
        except HicConfigError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            logger.exception("get_nanobody_info failed")
            return {"error": f"Query failed: {exc}"}

    def get_pipeline_status(self) -> Dict[str, Any]:
        """Report overall HIC mining pipeline progress (counts per processing_state status)."""
        try:
            repo = self._repo()
            return {"status_counts": repo.status_counts()}
        except HicConfigError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            logger.exception("get_pipeline_status failed")
            return {"error": f"Query failed: {exc}"}

    def list_processed_papers(
        self,
        status: Optional[str] = None,
        chain_type: Optional[str] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """List every paper resolved so far and its link, regardless of
        whether HIC data was actually extracted from it — includes papers
        still being fetched/classified, ones with no full text, ones judged
        irrelevant, and ones that failed, not just successful extractions.

        Use this when the user wants to see paper links during/after a run
        even though nothing has been extracted yet (query_hic_measurements
        only returns rows tied to actual extracted measurements).

        Args:
            status: optional filter, one of pending/resolved/fetched/
                no_fulltext/classified/irrelevant/extracted/failed.
            chain_type: optional filter, one of "VHH", "VNAR", "VHH/sdAb".
            limit: max rows to return, most-recently-updated first.
        """
        try:
            repo = self._repo()
            papers = repo.list_processed_papers(status=status, chain_type=chain_type, limit=limit)
            return {"papers": [_jsonable(p) for p in papers], "count": len(papers)}
        except HicConfigError as exc:
            return {"error": str(exc)}
        except ValueError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            logger.exception("list_processed_papers failed")
            return {"error": f"Query failed: {exc}"}

    def trigger_hic_mining_run(
        self,
        limit: int = 50,
        source_type: Optional[str] = None,
        chain_type: Optional[str] = None,
        wait: bool = False,
        max_wait_seconds: int = _DEFAULT_MAX_WAIT_SECONDS,
    ) -> Dict[str, Any]:
        """Start a HIC mining batch run, in the background or waiting for it to finish.

        Only call this on an explicit user request to start mining — it makes
        real LLM calls and external API requests and can run for minutes.

        Args:
            limit: max number of pending PLAbDab entries to process.
            source_type: optional filter, one of doi/pmid/pmcid/patent
                (applies once an entry's source paper has been resolved).
            chain_type: optional filter, one of "VHH", "VNAR", "VHH/sdAb"
                (known upfront from the PLAbDab CSV, applies to every entry).
            wait: if True, this call blocks until the run finishes (or
                max_wait_seconds elapses) and returns the final results
                directly — use this when the user wants results without
                having to ask again. If False (default), returns immediately
                with a job_id; report it back to the user so they can check
                later with get_hic_mining_job_status.
            max_wait_seconds: only used when wait=True — safety cap so this
                tool call can't block forever if something goes wrong.
        """
        try:
            config = HicConfig.from_env()
            config.require_postgres()
            config.require_contact_email()
        except HicConfigError as exc:
            return {"error": str(exc)}

        try:
            repo = self._repo()
        except Exception as exc:  # noqa: BLE001
            logger.exception("trigger_hic_mining_run: could not reach Postgres")
            return {"error": f"Could not reach Postgres: {exc}"}

        existing = repo.get_running_job()
        if existing and _hic_mining_process_alive(existing.get("pid")):
            return {
                "already_running": True,
                "job_id": existing["job_id"],
                "message": "A HIC mining run is already in progress; use get_hic_mining_job_status to check it.",
            }

        job_id = f"hic_{uuid.uuid4().hex[:12]}"
        log_dir = config.cache_dir / "jobs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{job_id}.log"

        cmd: List[str] = [
            sys.executable,
            "-m",
            "cs_copilot.pipelines.hic_mining.cli",
            "--limit",
            str(limit),
        ]
        if source_type:
            cmd += ["--source-type", source_type]
        if chain_type:
            cmd += ["--chain-type", chain_type]

        with open(log_path, "w") as log_file:
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        repo.create_job(
            job_id,
            pid=proc.pid,
            args={"limit": limit, "source_type": source_type, "chain_type": chain_type},
            log_path=str(log_path),
        )

        if not wait:
            return {
                "job_id": job_id,
                "status": "running",
                "log_path": str(log_path),
                "message": f"HIC mining run started for up to {limit} entries. "
                f"Check progress with get_hic_mining_job_status(job_id={job_id!r}).",
            }

        deadline = time.monotonic() + max_wait_seconds
        while time.monotonic() < deadline:
            if not _hic_mining_process_alive(proc.pid):
                job = _classify_dead_job(repo, {"job_id": job_id, "log_path": str(log_path)})
                return {
                    "job_id": job_id,
                    "status": job["status"],
                    "error": job.get("error"),
                    "status_counts": repo.status_counts(),
                    "message": f"HIC mining run {job['status']}.",
                }
            time.sleep(_POLL_INTERVAL_SECONDS)

        # Timed out waiting — the run is still going, hand back a job_id
        # rather than blocking indefinitely.
        return {
            "job_id": job_id,
            "status": "running",
            "log_path": str(log_path),
            "message": f"Still running after waiting {max_wait_seconds}s. "
            f"Check progress with get_hic_mining_job_status(job_id={job_id!r}).",
        }

    def get_hic_mining_job_status(self, job_id: str) -> Dict[str, Any]:
        """Check the status of a previously triggered HIC mining run.

        Also includes overall pipeline progress (processing_state counts) so
        the current run's effect is visible even mid-run.
        """
        try:
            repo = self._repo()
        except HicConfigError as exc:
            return {"error": str(exc)}

        job = repo.get_job(job_id)
        if job is None:
            return {"error": f"No job found for job_id={job_id!r}"}

        if job["status"] == "running" and not _hic_mining_process_alive(job.get("pid")):
            job = _classify_dead_job(repo, job)

        return {"job": _jsonable(job), "status_counts": repo.status_counts()}

    def export_references(
        self,
        nanobody_name: Optional[str] = None,
        plabdab_id: Optional[str] = None,
        chain_type: Optional[str] = None,
        session_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Export a downloadable Markdown references file listing every paper
        behind mined HIC measurements, with a clickable link to each.

        Call this whenever the user asks for a reference list, bibliography,
        citations, or "the papers" behind the data — not just when they ask
        to see individual measurements (use query_hic_measurements for that).
        Same filters as query_hic_measurements; omit all of them to export
        references for every mined paper.

        Args:
            nanobody_name: partial, case-insensitive match against the
                nanobody's name.
            plabdab_id: exact PLAbDab-nano id.
            chain_type: restrict to one chain type, one of "VHH", "VNAR",
                "VHH/sdAb".

        Returns a markdown-backticked file path — wrap it in <file>...</file>
        when showing it to the user so the UI renders it as a download.
        """
        try:
            repo = self._repo()
            docs = repo.list_reference_documents(
                nanobody_name=nanobody_name, plabdab_id=plabdab_id, chain_type=chain_type
            )
        except HicConfigError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            logger.exception("export_references failed")
            return {"error": f"Query failed: {exc}"}

        if not docs:
            return {"error": "No mined papers matched these filters — nothing to export."}

        content = _render_references_markdown(docs)
        saved = save_markdown_report(
            content=content, report_type="hic_references", session_state=session_state
        )
        return {"file": saved, "paper_count": len(docs)}

#!/usr/bin/env python
# coding: utf-8
"""
CLI entrypoint for the HIC mining pipeline: ``cscopilot-hic-mine``.

Plain argparse, no CLI framework — matches ``cs_copilot.cli``'s
framework-free style.
"""

import argparse
import logging
import sys
from typing import Dict, List, Optional

import requests

from .agents.knowledge import build_hic_knowledge
from .config import HicConfig, HicConfigError
from .db.engine import build_engine, init_schema
from .db.repository import HicRepository
from .schemas import PlabdabEntry
from .sources.id_resolution import UnresolvableSourceError, resolve_source_id
from .sources.plabdab import fetch_plabdab_csv, iter_plabdab_entries
from .workflow import build_hic_mining_workflow

logger = logging.getLogger(__name__)

_PENDING_STATUSES = ("pending",)
_TERMINAL_OK_STATUSES = ("extracted", "irrelevant", "no_fulltext")
_TERMINAL_FAIL_STATUSES = ("failed",)


def _load_entries(
    config: HicConfig, dataset: str, csv_path: Optional[str]
) -> Dict[str, PlabdabEntry]:
    from pathlib import Path

    path = Path(csv_path) if csv_path else fetch_plabdab_csv(config.cache_dir, dataset)
    return {e.plabdab_id: e for e in iter_plabdab_entries(path)}


def _run_dry_run(
    entries: Dict[str, PlabdabEntry],
    config: HicConfig,
    limit: Optional[int],
    chain_type: Optional[str] = None,
) -> None:
    """Preview load_entry + resolve_source_id only: no DB writes, no LLM calls, no fetch."""
    checked = 0
    for plabdab_id, entry in entries.items():
        if chain_type and entry.chain_type != chain_type:
            continue
        if limit is not None and checked >= limit:
            break
        checked += 1
        try:
            source = resolve_source_id(
                entry,
                contact_email=config.contact_email,
                openalex_api_key=config.openalex_api_key,
                timeout_seconds=config.request_timeout_seconds,
                rate_limit_delay_seconds=config.rate_limit_delay_seconds,
            )
            print(
                f"[dry-run] {plabdab_id}: would resolve -> {source.source_type}:{source.value} "
                f"(match_confidence={source.match_confidence:.2f}, oa_status={source.oa_status})"
            )
        except UnresolvableSourceError as exc:
            print(f"[dry-run] {plabdab_id}: UNRESOLVABLE -> {exc}")
        except requests.RequestException as exc:
            print(
                f"[dry-run] {plabdab_id}: RESOLUTION ERROR (transient upstream failure?) -> {exc}"
            )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cscopilot-hic-mine", description="Mine PLAbDab-nano for HIC/developability data"
    )
    parser.add_argument("--limit", type=int, default=None, help="process at most N pending entries")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="preview id resolution only, no writes/fetch/LLM calls",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="explicit no-op: batch runs always resume from processing_state",
    )
    parser.add_argument(
        "--source-type",
        choices=["doi", "pmid", "pmcid", "patent"],
        default=None,
        help="filter to entries whose resolved source_type matches (applies once resolved)",
    )
    parser.add_argument(
        "--source",
        choices=["all", "vhh", "vnar"],
        default="all",
        help="which PLAbDab dataset to load",
    )
    parser.add_argument(
        "--chain-type",
        choices=["VHH", "VNAR", "VHH/sdAb"],
        default=None,
        help="restrict this run to entries of this chain type "
        "(the CSV's own type column; independent of --source, which just "
        "picks which CSV file to load — e.g. --source all --chain-type VNAR "
        "processes only VNAR rows out of the combined dataset)",
    )
    parser.add_argument(
        "--csv-path", default=None, help="use an already-downloaded CSV instead of fetching"
    )
    parser.add_argument(
        "--seed-only", action="store_true", help="download+seed processing_state and exit"
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = HicConfig.from_env()
    entries = _load_entries(config, args.source, args.csv_path)
    logger.info(f"Loaded {len(entries)} PLAbDab entries from dataset={args.source}")

    if args.dry_run:
        _run_dry_run(entries, config, args.limit, chain_type=args.chain_type)
        return 0

    try:
        config.require_postgres()
    except HicConfigError as exc:
        logger.error(str(exc))
        return 2

    engine = build_engine(config)
    init_schema(engine)
    store = HicRepository(engine)

    if args.seed_only:
        inserted = store.seed_processing_state(entries.keys())
        logger.info(f"Seeded processing_state: {inserted} new entries")
        return 0

    store.seed_processing_state(entries.keys())

    from cs_copilot.model_config import load_model_from_config

    model = load_model_from_config()
    knowledge = build_hic_knowledge(config)
    workflow = build_hic_mining_workflow(
        config=config,
        store=store,
        knowledge=knowledge,
        model=model,
        entries_by_id=entries,
    )

    # When --chain-type is set, apply it in-memory against the loaded entries
    # (chain type comes from the CSV, not Postgres, so it can't be pushed
    # into get_pending's SQL like --source-type is) — fetch unlimited pending
    # ids first, then filter + limit.
    sql_limit = None if args.chain_type else args.limit
    pending_ids = store.get_pending(
        _PENDING_STATUSES, limit=sql_limit, source_type=args.source_type
    )
    if args.chain_type:
        pending_ids = [
            pid
            for pid in pending_ids
            if entries.get(pid) and entries[pid].chain_type == args.chain_type
        ]
        if args.limit is not None:
            pending_ids = pending_ids[: args.limit]
    logger.info(f"Processing {len(pending_ids)} pending entries")

    for plabdab_id in pending_ids:
        try:
            workflow.run(input=plabdab_id, session_id=f"hic-mining-{plabdab_id}")
        except Exception as exc:  # noqa: BLE001 - batch job must not die on one bad entry
            logger.error(f"{plabdab_id}: unhandled workflow error: {exc}")
            store.set_status(plabdab_id, "failed", error=str(exc), increment_attempts=True)

    counts = store.status_counts()
    logger.info(f"Final status counts: {counts}")
    for status, count in sorted(counts.items()):
        print(f"  {status}: {count}")

    any_failed = any(counts.get(s, 0) > 0 for s in _TERMINAL_FAIL_STATUSES)
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())

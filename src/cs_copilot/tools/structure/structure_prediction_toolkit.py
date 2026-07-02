#!/usr/bin/env python
# coding: utf-8
"""
Structure prediction toolkit: protein sequence(s) -> 3D structure.

Takes a single amino-acid sequence or a list of sequences and returns 3D
structures via free remote APIs, using a tiered strategy:

1. AlphaFold DB retrieval (genuine AlphaFold, retrieval-only, keyed by UniProt
   accession) -- an opportunistic fast-path used only when an accession is known.
2. ESMFold de-novo folding (folds arbitrary sequences, returns PDB directly) --
   the workhorse for novel/designed sequences with no accession.

Each predicted structure is persisted as a PDB artifact and only a compact
summary (paths, length, mean pLDDT, provenance) is returned to avoid flooding
the caller with large structure text -- mirroring the artifact-backed output
contract used by the peptide/molecular design toolkits.

The ESMFold call is isolated in ``_esmfold_predict_pdb`` so a paid hosted folder
(e.g. NVIDIA NIM ESMFold) can be swapped in later without touching the batch or
persistence logic.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from agno.agent import Agent
from agno.tools.toolkit import Toolkit

from cs_copilot.storage import S3, OutputOperation, operation_rel_path
from cs_copilot.tools.constants import (
    ALPHAFOLD_DB_API_URL,
    ESMFOLD_API_URL,
    ESMFOLD_MAX_SEQUENCE_LENGTH,
    STRUCTURE_API_RATE_LIMIT_DELAY,
    STRUCTURE_API_RETRIES,
    STRUCTURE_API_TIMEOUT,
)
from cs_copilot.tools.io.session_memory import register_session_object, update_state_targets

logger = logging.getLogger(__name__)

# Standard one-letter amino acids plus common ambiguity codes ESMFold tolerates.
# Kept local (not imported from the peptide toolkit) so this lightweight HTTP
# toolkit does not pull in torch/deepchemography at import time.
SUPPORTED_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYBUXZ")

STRUCTURE_ARTIFACT_DIR = "structures"
STRUCTURE_ARTIFACT_FORMAT = "pdb"

SourceBackend = Literal["alphafold_db", "esmfold"]
ReturnFormat = Literal["summary", "list"]


class StructurePredictionError(Exception):
    """Exception raised for structure-prediction related errors."""

    pass


@dataclass
class StructurePrediction:
    """Result of predicting a 3D structure for one input sequence."""

    structure_id: str
    sequence: Optional[str]
    original_sequence: Optional[str]
    valid: bool
    source: Optional[SourceBackend] = None
    length: Optional[int] = None
    mean_plddt: Optional[float] = None
    uniprot_accession: Optional[str] = None
    artifact_path: Optional[str] = None
    artifact_rel_path: Optional[str] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "structure_id": self.structure_id,
            "sequence": self.sequence,
            "original_sequence": self.original_sequence,
            "valid": self.valid,
            "source": self.source,
            "length": self.length,
            "mean_plddt": self.mean_plddt,
            "uniprot_accession": self.uniprot_accession,
            "artifact_path": self.artifact_path,
            "artifact_rel_path": self.artifact_rel_path,
            "error": self.error,
            "metadata": self.metadata,
        }


def _normalize_protein_sequence(raw_sequence: Any) -> Optional[str]:
    """Return a contiguous uppercase one-letter sequence, or ``None`` if empty.

    Accepts FASTA (drops ``>`` header lines), whitespace/comma/dash separated
    residues, and already-contiguous strings.
    """
    if not isinstance(raw_sequence, str):
        return None
    text = raw_sequence.strip()
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    lines = [line for line in lines if not line.startswith(">")]
    text = "".join(lines)
    for sep in (" ", "\t", ",", "-", "*"):
        text = text.replace(sep, "")
    text = text.upper()
    return text or None


def _mean_plddt_from_pdb(pdb_text: str) -> Optional[float]:
    """Mean per-residue pLDDT (0-100 scale) from a PDB's CA B-factor column.

    ESMFold and AlphaFold both store per-residue confidence (pLDDT) in the
    B-factor field; averaging the CA atoms gives a global confidence score.

    Sources disagree on scale: AlphaFold DB uses 0-100, but the public ESMFold
    (esmatlas) endpoint returns pLDDT on a 0-1 scale. We normalize the 0-1 case
    to 0-100 so a single confidence threshold works regardless of the tier that
    produced the structure.
    """
    values: List[float] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        # Fixed-width PDB: atom name in cols 13-16, B-factor in cols 61-66.
        if line[12:16].strip() != "CA":
            continue
        try:
            values.append(float(line[60:66]))
        except (ValueError, IndexError):
            continue
    if not values:
        return None
    # Rescale 0-1 pLDDT (esmatlas ESMFold) up to the canonical 0-100 scale.
    if max(values) <= 1.0:
        values = [value * 100.0 for value in values]
    return round(sum(values) / len(values), 2)


def _request_with_retries(method: str, url: str, **kwargs: Any):
    """Issue an HTTP request with exponential-backoff retries.

    Mirrors the retry style used elsewhere in the codebase (see
    ``autoencoder_toolkit._download_via_requests``).
    """
    import requests

    kwargs.setdefault("timeout", STRUCTURE_API_TIMEOUT)
    last_exc: Optional[Exception] = None
    for attempt in range(STRUCTURE_API_RETRIES):
        try:
            response = requests.request(method, url, **kwargs)
            response.raise_for_status()
            return response
        except Exception as exc:  # noqa: BLE001 - retry on any transport/HTTP error
            last_exc = exc
            if attempt == STRUCTURE_API_RETRIES - 1:
                break
            wait = 2**attempt
            logger.warning("%s %s failed (%r); retrying in %ss...", method, url, exc, wait)
            time.sleep(wait)
    raise StructurePredictionError(f"Remote request to {url} failed: {last_exc}") from last_exc


def _esmfold_predict_pdb(sequence: str) -> str:
    """Fold ``sequence`` de-novo with the ESMFold public API, returning PDB text.

    This is the single swap point for the folding backend: a paid hosted folder
    (e.g. NVIDIA NIM ESMFold) can replace the request here without changing any
    caller.
    """
    response = _request_with_retries("POST", ESMFOLD_API_URL, data=sequence)
    pdb_text = response.text
    if not pdb_text or "ATOM" not in pdb_text:
        raise StructurePredictionError("ESMFold returned an empty or invalid structure.")
    return pdb_text


def _alphafold_db_fetch(accession: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Retrieve a precomputed structure from AlphaFold DB by UniProt accession.

    Returns ``(pdb_text, metadata)`` on success, or ``None`` when the accession
    has no AlphaFold entry (so the caller can fall back to folding).
    """
    import requests

    url = f"{ALPHAFOLD_DB_API_URL}/{accession}"
    try:
        response = requests.get(url, timeout=STRUCTURE_API_TIMEOUT)
    except Exception as exc:  # noqa: BLE001
        logger.warning("AlphaFold DB lookup for %s failed: %r", accession, exc)
        return None
    if response.status_code == 404:
        return None
    try:
        response.raise_for_status()
        entries = response.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("AlphaFold DB response for %s unusable: %r", accession, exc)
        return None
    if not entries:
        return None

    entry = entries[0]
    pdb_url = entry.get("pdbUrl")
    if not pdb_url:
        return None
    pdb_response = _request_with_retries("GET", pdb_url)
    metadata = {
        "uniprot_accession": entry.get("uniprotAccession") or accession,
        "model_version": entry.get("latestVersion") or entry.get("modelCreatedDate"),
        "organism": entry.get("organismScientificName"),
        "global_plddt": entry.get("globalMetricValue"),
    }
    return pdb_response.text, metadata


def _save_structure_artifact(
    structure_id: str,
    pdb_text: str,
    *,
    session_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Persist a PDB structure as a workflow artifact and return its pointers."""
    rel_path = operation_rel_path(
        OutputOperation.STRUCTURE_PREDICTION,
        STRUCTURE_ARTIFACT_DIR,
        f"{structure_id}.{STRUCTURE_ARTIFACT_FORMAT}",
        session_state=session_state,
        workflow_slug="structure_prediction",
    )
    with S3.open(rel_path, "w") as handle:
        handle.write(pdb_text)
    return {
        "artifact_path": S3.path(rel_path),
        "artifact_rel_path": rel_path,
        "artifact_format": STRUCTURE_ARTIFACT_FORMAT,
    }


def _coerce_sequence_list(sequences: Union[str, Sequence[str]]) -> List[Any]:
    """Normalize the ``sequences`` argument into a list (single string -> 1 item)."""
    if isinstance(sequences, str):
        return [sequences]
    if isinstance(sequences, Sequence):
        return list(sequences)
    return [sequences]


def _coerce_accession_list(
    accessions: Optional[Union[str, Sequence[str]]], n: int
) -> List[Optional[str]]:
    """Align UniProt accessions to the sequence list, padding with ``None``."""
    if accessions is None:
        return [None] * n
    if isinstance(accessions, str):
        items: List[Optional[str]] = [accessions]
    else:
        items = list(accessions)
    if len(items) < n:
        items = items + [None] * (n - len(items))
    return [str(a).strip() or None if a is not None else None for a in items[:n]]


def _compact_structure_preview(
    predictions: Sequence[Dict[str, Any]], *, limit: int = 5
) -> List[Dict[str, Any]]:
    """Small preview of predictions for compact summary returns."""
    preview: List[Dict[str, Any]] = []
    for item in list(predictions or [])[:limit]:
        preview.append(
            {
                "structure_id": item.get("structure_id"),
                "valid": item.get("valid"),
                "source": item.get("source"),
                "length": item.get("length"),
                "mean_plddt": item.get("mean_plddt"),
                "artifact_path": item.get("artifact_path"),
                "error": item.get("error"),
            }
        )
    return preview


class StructurePredictionToolkit(Toolkit):
    """
    Predict 3D structures for protein sequences via remote AlphaFold DB / ESMFold.

    Input format: one-letter amino acid sequence(s), contiguous or whitespace
    separated, optionally FASTA. Example: "EVQLVESGGGLVQPGGSLRLSCAAS..."

    For a known UniProt accession the genuine AlphaFold DB structure is retrieved;
    otherwise the sequence is folded de-novo with ESMFold. Structures are saved as
    PDB artifacts and a compact summary is returned.
    """

    def __init__(self) -> None:
        super().__init__("structure_prediction")
        self.register(self.predict_structures)

    def predict_structures(
        self,
        sequences: Union[str, List[str]],
        uniprot_accessions: Optional[Union[str, List[str]]] = None,
        prefer_alphafold_db: bool = True,
        max_sequence_length: int = ESMFOLD_MAX_SEQUENCE_LENGTH,
        session_key: str = "predicted_structures",
        return_format: ReturnFormat = "summary",
        agent: Optional[Agent] = None,
        session_state: Optional[Dict[str, Any]] = None,
        _source_tool: str = "predict_structures",
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Predict 3D structures for one or more protein sequences.

        Retrieves the genuine AlphaFold structure from AlphaFold DB when a UniProt
        accession is provided; otherwise folds the sequence de-novo with ESMFold.
        Each structure is persisted as a PDB artifact. Invalid or over-length
        sequences are flagged and skipped without aborting the batch.

        Args:
            sequences: A single amino-acid sequence or a list of sequences
                (contiguous, whitespace separated, or FASTA).
            uniprot_accessions: Optional UniProt accession or list aligned to
                ``sequences``; when provided, AlphaFold DB retrieval is attempted
                first for that sequence.
            prefer_alphafold_db: When True and an accession is available, try
                AlphaFold DB retrieval before folding.
            max_sequence_length: Sequences longer than this are flagged and
                skipped (ESMFold public endpoint rejects very long inputs).
            session_key: Session-state key for the artifact-set pointer.
            return_format: "summary" persists artifacts and returns a compact
                manifest; "list" returns the per-structure records directly.
            agent: Injected by the runtime; do not set manually.
            session_state: Injected by the runtime; do not set manually.

        Returns:
            A compact summary dict (summary mode) or a list of per-structure
            result dicts (list mode). Structure text is never returned inline;
            use ``artifact_path`` to load the PDB.
        """
        seq_list = _coerce_sequence_list(sequences)
        if not seq_list:
            raise StructurePredictionError("At least one sequence is required.")
        accession_list = _coerce_accession_list(uniprot_accessions, len(seq_list))

        # Persist artifacts against a single state (or None); the workflow root is
        # derived from the storage session, so persistence works without state.
        state_targets = update_state_targets(agent, session_state)
        persist_state: Optional[Dict[str, Any]] = state_targets[0] if state_targets else None

        predictions: List[StructurePrediction] = []
        for index, raw_sequence in enumerate(seq_list):
            structure_id = f"struct_{index + 1:03d}"
            accession = accession_list[index]
            predictions.append(
                self._predict_one(
                    structure_id,
                    raw_sequence,
                    accession=accession,
                    prefer_alphafold_db=prefer_alphafold_db,
                    max_sequence_length=max_sequence_length,
                    persist_state=persist_state,
                )
            )
            # Be polite to the free endpoints between successful remote calls.
            if index < len(seq_list) - 1:
                time.sleep(STRUCTURE_API_RATE_LIMIT_DELAY)

        prediction_dicts = [prediction.to_dict() for prediction in predictions]
        valid = [p for p in prediction_dicts if p["valid"]]
        by_source: Dict[str, int] = {}
        for item in valid:
            source = str(item.get("source"))
            by_source[source] = by_source.get(source, 0) + 1

        registered_id: Optional[str] = None
        for state in state_targets:
            state[session_key] = {
                "count_total": len(prediction_dicts),
                "count_valid": len(valid),
                "by_source": by_source,
                "preview": _compact_structure_preview(prediction_dicts),
            }
            registered_id = register_session_object(
                state,
                "analysis",
                {
                    "analysis_type": "structure_prediction",
                    "session_key": session_key,
                    "count_total": len(prediction_dicts),
                    "count_valid": len(valid),
                    "by_source": by_source,
                    "structures": prediction_dicts,
                },
                label=f"Structure prediction ({len(valid)}/{len(prediction_dicts)})",
                source_agent=getattr(agent, "name", None),
                source_tool=_source_tool,
                set_current=True,
                current_role="analysis",
            )

        if return_format == "list":
            return prediction_dicts

        return {
            "count_total": len(prediction_dicts),
            "count_valid": len(valid),
            "count_failed": len(prediction_dicts) - len(valid),
            "by_source": by_source,
            "session_key": session_key,
            "registered_analysis_id": registered_id,
            "preview": _compact_structure_preview(prediction_dicts),
            "note": (
                f"Predicted {len(valid)}/{len(prediction_dicts)} structures. PDB files "
                "saved as artifacts; use each structure's artifact_path to load the "
                "structure. Set return_format='list' for full per-structure records."
            ),
        }

    def _predict_one(
        self,
        structure_id: str,
        raw_sequence: Any,
        *,
        accession: Optional[str],
        prefer_alphafold_db: bool,
        max_sequence_length: int,
        persist_state: Optional[Dict[str, Any]],
    ) -> StructurePrediction:
        """Predict, validate, and persist a single sequence's structure."""
        normalized = _normalize_protein_sequence(raw_sequence)
        original = str(raw_sequence) if raw_sequence is not None else None
        if normalized is None:
            return StructurePrediction(
                structure_id=structure_id,
                sequence=None,
                original_sequence=original,
                valid=False,
                error="Sequence must be a non-empty string.",
            )

        invalid = sorted(
            {residue for residue in normalized if residue not in SUPPORTED_AMINO_ACIDS}
        )
        if invalid:
            return StructurePrediction(
                structure_id=structure_id,
                sequence=None,
                original_sequence=original,
                length=len(normalized),
                valid=False,
                error=f"Unsupported residue(s): {', '.join(invalid)}.",
            )

        pdb_text: Optional[str] = None
        source: Optional[SourceBackend] = None
        metadata: Dict[str, Any] = {}

        # Tier 1: genuine AlphaFold retrieval when an accession is known.
        if accession and prefer_alphafold_db:
            try:
                fetched = _alphafold_db_fetch(accession)
            except StructurePredictionError as exc:
                logger.warning("AlphaFold DB fetch error for %s: %s", accession, exc)
                fetched = None
            if fetched is not None:
                pdb_text, metadata = fetched
                source = "alphafold_db"

        # Tier 2: de-novo folding fallback for novel/designed sequences.
        if pdb_text is None:
            if len(normalized) > max_sequence_length:
                return StructurePrediction(
                    structure_id=structure_id,
                    sequence=normalized,
                    original_sequence=original,
                    length=len(normalized),
                    uniprot_accession=accession,
                    valid=False,
                    error=(
                        f"Sequence length {len(normalized)} exceeds ESMFold max "
                        f"{max_sequence_length}; no AlphaFold DB entry available."
                    ),
                )
            try:
                pdb_text = _esmfold_predict_pdb(normalized)
                source = "esmfold"
            except StructurePredictionError as exc:
                return StructurePrediction(
                    structure_id=structure_id,
                    sequence=normalized,
                    original_sequence=original,
                    length=len(normalized),
                    uniprot_accession=accession,
                    valid=False,
                    error=str(exc),
                )

        try:
            artifact = _save_structure_artifact(structure_id, pdb_text, session_state=persist_state)
        except Exception as exc:  # noqa: BLE001
            return StructurePrediction(
                structure_id=structure_id,
                sequence=normalized,
                original_sequence=original,
                length=len(normalized),
                source=source,
                uniprot_accession=accession,
                valid=False,
                error=f"Failed to persist structure artifact: {exc}",
            )

        return StructurePrediction(
            structure_id=structure_id,
            sequence=normalized,
            original_sequence=original,
            valid=True,
            source=source,
            length=len(normalized),
            mean_plddt=_mean_plddt_from_pdb(pdb_text),
            uniprot_accession=accession,
            artifact_path=artifact["artifact_path"],
            artifact_rel_path=artifact["artifact_rel_path"],
            metadata=metadata,
        )

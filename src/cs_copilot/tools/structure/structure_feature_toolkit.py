#!/usr/bin/env python
# coding: utf-8
"""
Structure feature toolkit: protein 3D structure (PDB) -> ML-ready descriptors.

Consumes the PDB artifacts produced by ``StructurePredictionToolkit`` (or any
PDB path / raw PDB text) and computes descriptors at three scales, following the
``protein_sasa_3d_descriptors`` proposal:

1. Surface / exposure -- total, polar and apolar SASA, per-residue SASA/RSA,
   buried-residue fraction, exposed-hydrophobic and buried-polar counts
   (FreeSASA, Shrake-Rupley).
2. Shape / secondary structure -- radius of gyration, asphericity, and
   helix/sheet/coil fractions (numpy geometry + Biotite ``annotate_sse``, which
   needs no external DSSP executable).
3. Contacts / confidence -- CA contact-map statistics (density, long-range
   fraction) and pLDDT statistics from the B-factor column for folded models.

Each structure yields a compact flat feature dict (returned inline, ML-ready)
plus a persisted per-residue SASA/RSA CSV artifact; the combined one-row-per-
structure feature table is also saved as a CSV artifact and registered as a
session dataset -- mirroring the artifact-backed output contract used by the
structure prediction and design toolkits.

The heavy scientific dependencies (``freesasa``, ``biotite``) are imported
lazily inside the compute helpers and are declared under the ``structure``
optional extra, so importing this module stays cheap and MCP-safe.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

from agno.agent import Agent
from agno.tools.toolkit import Toolkit

from cs_copilot.storage import S3, OutputOperation, operation_rel_path
from cs_copilot.tools.constants import (
    CA_CONTACT_THRESHOLD_A,
    LONG_RANGE_CONTACT_SEPARATION,
    PLDDT_CONFIDENT_THRESHOLD,
    RSA_BURIED_THRESHOLD,
    SASA_N_POINTS,
    SASA_PROBE_RADIUS,
)
from cs_copilot.tools.io.session_memory import register_session_object, update_state_targets

logger = logging.getLogger(__name__)

FEATURE_ARTIFACT_DIR = "features"

# Three-letter residue classes for exposure descriptors. Hydrophobic set follows
# the common apolar core residues; the polar set covers polar/charged residues.
HYDROPHOBIC_RESIDUES = frozenset({"ALA", "VAL", "LEU", "ILE", "PHE", "MET", "TRP", "PRO", "CYS"})
POLAR_RESIDUES = frozenset({"SER", "THR", "ASN", "GLN", "TYR", "HIS", "LYS", "ARG", "ASP", "GLU"})

ReturnFormat = Literal["summary", "list"]


class StructureFeatureError(Exception):
    """Exception raised for structure-featurization related errors."""

    pass


@dataclass
class StructureFeatures:
    """Computed 3D descriptors for one input structure."""

    structure_id: str
    source_path: Optional[str]
    valid: bool
    features: Dict[str, Any] = field(default_factory=dict)
    residue_artifact_path: Optional[str] = None
    residue_artifact_rel_path: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "structure_id": self.structure_id,
            "source_path": self.source_path,
            "valid": self.valid,
            "features": self.features,
            "residue_artifact_path": self.residue_artifact_path,
            "residue_artifact_rel_path": self.residue_artifact_rel_path,
            "error": self.error,
        }


# --------------------------------------------------------------------------- #
# Input loading
# --------------------------------------------------------------------------- #
def _looks_like_pdb_text(value: str) -> bool:
    """Heuristic: raw PDB text (vs. a path) carries ATOM/HEADER records."""
    if "\n" not in value:
        return False
    head = value[:4096]
    return ("ATOM  " in head) or head.lstrip().startswith(("HEADER", "ATOM", "MODEL"))


def _load_pdb_text(structure: str) -> str:
    """Return PDB text from raw text, an artifact path, or a storage rel path."""
    if not isinstance(structure, str) or not structure.strip():
        raise StructureFeatureError("Structure must be a non-empty path or PDB text.")
    if _looks_like_pdb_text(structure):
        return structure
    try:
        with S3.open(structure, "r") as handle:
            text = handle.read()
    except Exception as exc:  # noqa: BLE001
        raise StructureFeatureError(f"Could not read structure '{structure}': {exc}") from exc
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not text or "ATOM" not in text:
        raise StructureFeatureError(f"'{structure}' does not contain a valid PDB structure.")
    return text


# --------------------------------------------------------------------------- #
# SASA (FreeSASA)
# --------------------------------------------------------------------------- #
def _compute_sasa(pdb_text: str) -> Dict[str, Any]:
    """Compute structure- and residue-level SASA/RSA with FreeSASA.

    Returns a dict with ``summary`` (structure-level descriptors) and
    ``residues`` (list of per-residue records). FreeSASA parses a file path, so
    the PDB text is materialized to a temporary file first.
    """
    import freesasa

    # FreeSASA logs parse errors to stderr; keep it quiet for expected skips.
    freesasa.setVerbosity(freesasa.silent)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as tmp:
            tmp.write(pdb_text)
            tmp_path = tmp.name

        structure = freesasa.Structure(
            tmp_path,
            None,
            {"hetatm": False, "hydrogen": False, "skip-unknown": True},
        )
        params = freesasa.Parameters(
            {
                "algorithm": freesasa.ShrakeRupley,
                "probe-radius": SASA_PROBE_RADIUS,
                "n-points": SASA_N_POINTS,
                "n-threads": 1,
            }
        )
        result = freesasa.calc(structure, params)
        classes = freesasa.classifyResults(result, structure)
        residue_areas = result.residueAreas()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    total_area = float(result.totalArea())
    polar = float(classes.get("Polar", float("nan")))
    apolar = float(classes.get("Apolar", float("nan")))

    residues: List[Dict[str, Any]] = []
    residue_sasa: List[float] = []
    exposed_hydrophobic = 0
    buried_polar = 0
    buried_total = 0
    for chain_id, chain_residues in residue_areas.items():
        for resnum, area in chain_residues.items():
            rsa = float(area.relativeTotal) if area.hasRelativeAreas else float("nan")
            resname = str(area.residueType).strip().upper()
            residues.append(
                {
                    "chain": chain_id,
                    "residue_number": resnum,
                    "residue_name": resname,
                    "sasa_total_A2": round(float(area.total), 3),
                    "sasa_polar_A2": round(float(area.polar), 3),
                    "sasa_apolar_A2": round(float(area.apolar), 3),
                    "sasa_main_chain_A2": round(float(area.mainChain), 3),
                    "sasa_side_chain_A2": round(float(area.sideChain), 3),
                    "rsa_total": round(rsa, 4) if rsa == rsa else None,  # NaN check
                }
            )
            residue_sasa.append(float(area.total))
            is_exposed = rsa == rsa and rsa >= RSA_BURIED_THRESHOLD
            is_buried = rsa == rsa and rsa < RSA_BURIED_THRESHOLD
            if is_buried:
                buried_total += 1
            if is_exposed and resname in HYDROPHOBIC_RESIDUES:
                exposed_hydrophobic += 1
            if is_buried and resname in POLAR_RESIDUES:
                buried_polar += 1

    import numpy as np

    residue_sasa_arr = np.asarray(residue_sasa, dtype=float)
    n_res = int(residue_sasa_arr.size)
    summary = {
        "sasa_total_A2": round(total_area, 3),
        "sasa_polar_A2": round(polar, 3),
        "sasa_apolar_A2": round(apolar, 3),
        "sasa_polar_fraction": round(polar / total_area, 4) if total_area else None,
        "sasa_apolar_fraction": round(apolar / total_area, 4) if total_area else None,
        "sasa_mean_residue_A2": round(float(residue_sasa_arr.mean()), 3) if n_res else None,
        "sasa_std_residue_A2": round(float(residue_sasa_arr.std()), 3) if n_res else None,
        "sasa_max_residue_A2": round(float(residue_sasa_arr.max()), 3) if n_res else None,
        "buried_residue_fraction": round(buried_total / n_res, 4) if n_res else None,
        "exposed_hydrophobic_residue_count": exposed_hydrophobic,
        "buried_polar_residue_count": buried_polar,
    }
    return {"summary": summary, "residues": residues}


# --------------------------------------------------------------------------- #
# Geometry, secondary structure, contacts, confidence (Biotite + numpy)
# --------------------------------------------------------------------------- #
def _load_atom_array(pdb_text: str):
    """Parse PDB text into a peptide-only Biotite ``AtomArray`` (first model)."""
    import biotite.structure as struc
    from biotite.structure.io.pdb import PDBFile

    pdb_file = PDBFile.read(io.StringIO(pdb_text))
    # b_factor carries pLDDT for predicted models; Biotite only reads it when
    # explicitly requested via extra_fields.
    atoms = pdb_file.get_structure(model=1, extra_fields=["b_factor"])
    atoms = atoms[struc.filter_amino_acids(atoms)]
    if atoms.array_length() == 0:
        raise StructureFeatureError("No protein atoms found in structure.")
    return atoms


def _geometry_descriptors(atoms) -> Dict[str, Any]:
    """Radius of gyration and asphericity from CA coordinates."""
    import numpy as np

    ca = atoms[atoms.atom_name == "CA"]
    coords = np.asarray(ca.coord, dtype=float)
    if coords.shape[0] < 2:
        return {"radius_of_gyration_A": None, "asphericity": None}

    centered = coords - coords.mean(axis=0)
    rg = float(np.sqrt((centered**2).sum(axis=1).mean()))

    # Gyration tensor eigenvalues -> asphericity (0 = spherical, 1 = rod-like).
    gyration = (centered.T @ centered) / centered.shape[0]
    eigenvalues = np.sort(np.linalg.eigvalsh(gyration))
    lam = eigenvalues
    trace = float(lam.sum())
    if trace > 0:
        asphericity = float((lam[2] - 0.5 * (lam[0] + lam[1])) / trace)
    else:
        asphericity = None
    return {
        "radius_of_gyration_A": round(rg, 3),
        "asphericity": round(asphericity, 4) if asphericity is not None else None,
    }


def _secondary_structure_fractions(atoms) -> Dict[str, Any]:
    """Helix/sheet/coil fractions via Biotite P-SEA ``annotate_sse`` (no DSSP)."""
    import biotite.structure as struc
    import numpy as np

    labels: List[str] = []
    for chain_id in np.unique(atoms.chain_id):
        chain = atoms[atoms.chain_id == chain_id]
        try:
            sse = struc.annotate_sse(chain)
        except Exception as exc:  # noqa: BLE001 - short/odd chains can fail P-SEA
            logger.debug("annotate_sse failed for chain %s: %r", chain_id, exc)
            continue
        labels.extend(str(code) for code in sse)

    if not labels:
        return {"helix_fraction": None, "sheet_fraction": None, "coil_fraction": None}

    total = len(labels)
    helix = sum(1 for code in labels if code == "a")
    sheet = sum(1 for code in labels if code == "b")
    coil = total - helix - sheet
    return {
        "helix_fraction": round(helix / total, 4),
        "sheet_fraction": round(sheet / total, 4),
        "coil_fraction": round(coil / total, 4),
    }


def _contact_descriptors(atoms) -> Dict[str, Any]:
    """CA contact-map statistics: contact count, density, long-range fraction."""
    import numpy as np

    ca = atoms[atoms.atom_name == "CA"]
    coords = np.asarray(ca.coord, dtype=float)
    n = coords.shape[0]
    if n < 2:
        return {
            "n_residues": int(n),
            "ca_contacts": 0,
            "ca_contact_density": None,
            "long_range_contact_fraction": None,
        }

    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=-1))
    iu, ju = np.triu_indices(n, k=1)
    seq_sep = ju - iu
    within = dist[iu, ju] <= CA_CONTACT_THRESHOLD_A
    contacts = int(within.sum())
    long_range = int((within & (seq_sep > LONG_RANGE_CONTACT_SEPARATION)).sum())
    return {
        "n_residues": int(n),
        "ca_contacts": contacts,
        "ca_contact_density": round(contacts / n, 4),
        "long_range_contact_fraction": round(long_range / contacts, 4) if contacts else None,
    }


def _plddt_descriptors(atoms) -> Dict[str, Any]:
    """pLDDT statistics from CA B-factors (0-100 scale, rescaled if 0-1)."""
    import numpy as np

    ca = atoms[atoms.atom_name == "CA"]
    try:
        b = np.asarray(ca.b_factor, dtype=float)
    except Exception:  # noqa: BLE001 - b_factor annotation may be absent
        return {"mean_plddt": None, "min_plddt": None, "confident_residue_fraction": None}
    b = b[np.isfinite(b)]
    if b.size == 0:
        return {"mean_plddt": None, "min_plddt": None, "confident_residue_fraction": None}
    if float(b.max()) <= 1.0:
        b = b * 100.0
    confident = float((b >= PLDDT_CONFIDENT_THRESHOLD).mean())
    return {
        "mean_plddt": round(float(b.mean()), 2),
        "min_plddt": round(float(b.min()), 2),
        "confident_residue_fraction": round(confident, 4),
    }


def _structure_shape(atoms) -> Dict[str, Any]:
    """Atom/residue/chain counts."""
    import numpy as np

    ca = atoms[atoms.atom_name == "CA"]
    return {
        "n_atoms": int(atoms.array_length()),
        "n_residues": int(ca.array_length()),
        "n_chains": int(np.unique(atoms.chain_id).size),
    }


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def _save_csv_artifact(
    filename: str,
    df,
    *,
    session_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Persist a DataFrame as a CSV artifact under the structure feature folder."""
    rel_path = operation_rel_path(
        OutputOperation.STRUCTURE_PREDICTION,
        FEATURE_ARTIFACT_DIR,
        filename,
        session_state=session_state,
        workflow_slug="structure_prediction",
    )
    with S3.open(rel_path, "w") as handle:
        handle.write(df.to_csv(index=False))
    return {"artifact_path": S3.path(rel_path), "artifact_rel_path": rel_path}


def _coerce_structure_list(structures: Union[str, Sequence[str]]) -> List[Any]:
    """Normalize the ``structures`` argument into a list (single -> 1 item)."""
    if isinstance(structures, str):
        return [structures]
    if isinstance(structures, Sequence):
        return list(structures)
    return [structures]


def _coerce_id_list(ids: Optional[Union[str, Sequence[str]]], n: int) -> List[Optional[str]]:
    """Align explicit structure ids to the input list, padding with ``None``."""
    if ids is None:
        return [None] * n
    if isinstance(ids, str):
        items: List[Optional[str]] = [ids]
    else:
        items = list(ids)
    if len(items) < n:
        items = items + [None] * (n - len(items))
    return [str(i).strip() or None if i is not None else None for i in items[:n]]


def _compact_feature_preview(
    results: Sequence[Dict[str, Any]], *, limit: int = 5
) -> List[Dict[str, Any]]:
    """Small preview of feature records for compact summary returns."""
    preview: List[Dict[str, Any]] = []
    for item in list(results or [])[:limit]:
        features = item.get("features") or {}
        preview.append(
            {
                "structure_id": item.get("structure_id"),
                "valid": item.get("valid"),
                "n_residues": features.get("n_residues"),
                "sasa_total_A2": features.get("sasa_total_A2"),
                "radius_of_gyration_A": features.get("radius_of_gyration_A"),
                "helix_fraction": features.get("helix_fraction"),
                "sheet_fraction": features.get("sheet_fraction"),
                "mean_plddt": features.get("mean_plddt"),
                "error": item.get("error"),
            }
        )
    return preview


class StructureFeatureToolkit(Toolkit):
    """
    Compute ML-ready 3D descriptors from protein structures (PDB).

    Input: one PDB structure or a list of them, given as artifact paths (the
    ``artifact_path``/``artifact_rel_path`` returned by ``predict_structures``),
    storage-relative paths, or raw PDB text.

    For each structure it computes surface (SASA/RSA, buried/exposed counts),
    shape (radius of gyration, asphericity), secondary-structure fractions,
    CA contact statistics, and pLDDT statistics, returning a flat feature dict
    per structure and persisting a per-residue SASA CSV plus a combined feature
    table as artifacts.

    Note: pLDDT is only meaningful for predicted models (AlphaFold/ESMFold) that
    store confidence in the B-factor column; for experimental structures those
    fields reflect crystallographic B-factors instead.
    """

    def __init__(self) -> None:
        super().__init__("structure_features")
        self.register(self.featurize_structures)

    def featurize_structures(
        self,
        structures: Union[str, List[str]],
        structure_ids: Optional[Union[str, List[str]]] = None,
        feature_prefix: str = "desc3d_",
        session_key: str = "structure_features",
        return_format: ReturnFormat = "summary",
        agent: Optional[Agent] = None,
        session_state: Optional[Dict[str, Any]] = None,
        _source_tool: str = "featurize_structures",
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Compute 3D structural descriptors for one or more protein structures.

        Each input is loaded (from an artifact path, storage-relative path, or
        raw PDB text), then featurized into surface (SASA/RSA), shape, secondary
        structure, contact, and confidence descriptors. A per-residue SASA CSV is
        saved per structure and a combined feature table (one row per structure)
        is saved and registered as a session dataset. Failures are flagged per
        structure without aborting the batch.

        The combined feature table mirrors the small-molecule feature convention
        (``MolecularFeatureToolkit``): an id column plus numeric, prefix-namespaced
        descriptor columns. The default ``desc3d_`` prefix parallels the ``desc_``
        RDKit / ``fp_`` fingerprint namespaces, so the table is a drop-in
        ``feature_csv`` for ``build_tabular_qsar_dataset`` (join on ``structure_id``)
        and is consumed by the tabular prediction backends (LightGBM/TabICL/
        Ensemble) exactly like a small-molecule descriptor table.

        Args:
            structures: A single PDB structure or a list, each as an artifact
                path, storage-relative path, or raw PDB text.
            structure_ids: Optional id or list aligned to ``structures`` used to
                label outputs; defaults to ``struct_001``, ``struct_002``, ...
            feature_prefix: Prefix applied to every descriptor column in the
                combined feature table (the ``structure_id`` join key is left
                unprefixed). Defaults to ``desc3d_``; pass "" to disable.
            session_key: Session-state key for the feature-set pointer.
            return_format: "summary" persists artifacts and returns a compact
                manifest; "list" returns the per-structure feature records.
            agent: Injected by the runtime; do not set manually.
            session_state: Injected by the runtime; do not set manually.

        Returns:
            A compact summary dict (summary mode) or a list of per-structure
            feature dicts (list mode). The per-structure ``features`` dict uses
            bare descriptor names; the persisted combined CSV applies
            ``feature_prefix``. Per-residue SASA is saved as a CSV artifact; use
            ``residue_artifact_path`` to load it.
        """
        import pandas as pd

        structure_list = _coerce_structure_list(structures)
        if not structure_list:
            raise StructureFeatureError("At least one structure is required.")
        id_list = _coerce_id_list(structure_ids, len(structure_list))

        state_targets = update_state_targets(agent, session_state)
        persist_state: Optional[Dict[str, Any]] = state_targets[0] if state_targets else None

        results: List[StructureFeatures] = []
        for index, structure in enumerate(structure_list):
            structure_id = id_list[index] or f"struct_{index + 1:03d}"
            results.append(self._featurize_one(structure_id, structure, persist_state))

        result_dicts = [result.to_dict() for result in results]
        valid = [r for r in result_dicts if r["valid"]]

        # Combined one-row-per-structure feature table (valid structures only).
        # Descriptor columns are prefix-namespaced (default ``desc3d_``) to match
        # the small-molecule feature convention; ``structure_id`` stays the bare
        # join key so the table plugs into build_tabular_qsar_dataset.
        prefix = str(feature_prefix or "")
        combined_artifact: Dict[str, str] = {}
        if valid:
            rows = []
            for record in valid:
                row = {"structure_id": record["structure_id"]}
                for key, value in record["features"].items():
                    row[f"{prefix}{key}"] = value
                rows.append(row)
            try:
                combined_artifact = _save_csv_artifact(
                    "structure_features.csv",
                    pd.DataFrame(rows),
                    session_state=persist_state,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to persist combined feature table: %s", exc)

        registered_id: Optional[str] = None
        for state in state_targets:
            state[session_key] = {
                "count_total": len(result_dicts),
                "count_valid": len(valid),
                "features_table_path": combined_artifact.get("artifact_path"),
                "preview": _compact_feature_preview(result_dicts),
            }
            registered_id = register_session_object(
                state,
                "dataset",
                {
                    "dataset_type": "structure_features",
                    "session_key": session_key,
                    "count_total": len(result_dicts),
                    "count_valid": len(valid),
                    "features_table_path": combined_artifact.get("artifact_path"),
                    "features_table_rel_path": combined_artifact.get("artifact_rel_path"),
                    "structures": result_dicts,
                },
                label=f"Structure features ({len(valid)}/{len(result_dicts)})",
                source_agent=getattr(agent, "name", None),
                source_tool=_source_tool,
                set_current=True,
                current_role="dataset",
            )

        if return_format == "list":
            return result_dicts

        return {
            "count_total": len(result_dicts),
            "count_valid": len(valid),
            "count_failed": len(result_dicts) - len(valid),
            "features_table_path": combined_artifact.get("artifact_path"),
            "feature_prefix": prefix,
            "join_key": "structure_id",
            "session_key": session_key,
            "registered_dataset_id": registered_id,
            "preview": _compact_feature_preview(result_dicts),
            "note": (
                f"Featurized {len(valid)}/{len(result_dicts)} structures. Combined "
                f"feature table (descriptor columns prefixed '{prefix}', keyed on "
                "structure_id) and per-residue SASA saved as CSV artifacts. The "
                "table is a drop-in feature_csv for build_tabular_qsar_dataset and "
                "the tabular prediction backends. Set return_format='list' for full "
                "per-structure feature records."
            ),
        }

    def _featurize_one(
        self,
        structure_id: str,
        structure: Any,
        persist_state: Optional[Dict[str, Any]],
    ) -> StructureFeatures:
        """Load, featurize, and persist descriptors for a single structure."""
        source_path = structure if isinstance(structure, str) and "\n" not in structure else None
        try:
            pdb_text = _load_pdb_text(structure)
        except StructureFeatureError as exc:
            return StructureFeatures(
                structure_id=structure_id,
                source_path=source_path,
                valid=False,
                error=str(exc),
            )

        try:
            sasa = _compute_sasa(pdb_text)
            atoms = _load_atom_array(pdb_text)
            features: Dict[str, Any] = {}
            features.update(_structure_shape(atoms))
            features.update(sasa["summary"])
            features.update(_geometry_descriptors(atoms))
            features.update(_secondary_structure_fractions(atoms))
            features.update(_contact_descriptors(atoms))
            features.update(_plddt_descriptors(atoms))
        except StructureFeatureError as exc:
            return StructureFeatures(
                structure_id=structure_id,
                source_path=source_path,
                valid=False,
                error=str(exc),
            )
        except ImportError as exc:
            raise StructureFeatureError(
                "Structure featurization requires the 'structure' extra "
                "(freesasa, biotite). Install with: uv sync --extra structure"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - one bad structure must not abort the batch
            logger.warning("Featurization failed for %s: %r", structure_id, exc)
            return StructureFeatures(
                structure_id=structure_id,
                source_path=source_path,
                valid=False,
                error=f"Featurization failed: {exc}",
            )

        residue_artifact: Dict[str, str] = {}
        residues = sasa.get("residues") or []
        if residues:
            try:
                import pandas as pd

                residue_artifact = _save_csv_artifact(
                    f"{structure_id}_residues.csv",
                    pd.DataFrame(residues),
                    session_state=persist_state,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to persist residue SASA for %s: %s", structure_id, exc)

        return StructureFeatures(
            structure_id=structure_id,
            source_path=source_path,
            valid=True,
            features=features,
            residue_artifact_path=residue_artifact.get("artifact_path"),
            residue_artifact_rel_path=residue_artifact.get("artifact_rel_path"),
        )

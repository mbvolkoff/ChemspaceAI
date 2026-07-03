"""Structure prediction MCP tool specs."""

from __future__ import annotations

from typing import List

from ..facades.blast_search import blast_search_facade
from ..facades.structure_features import structure_feature_facade
from ..facades.structure_prediction import structure_prediction_facade
from ..facades.structure_qsar import structure_qsar_facade
from ..tool_adapter import ToolSpec

SPECS: List[ToolSpec] = [
    ToolSpec(
        mcp_name="predict_structures",
        toolkit_factory=structure_prediction_facade,
        method="predict_structures",
        summary=(
            "Predict 3D structures for one or more protein sequences via AlphaFold "
            "DB retrieval (known UniProt accession) or ESMFold de-novo folding; "
            "saves a PDB artifact per structure."
        ),
        read_only=False,
        open_world=False,
        run_in_worker_process=True,
        worker_timeout_s=1800.0,
    ),
    ToolSpec(
        mcp_name="featurize_structures",
        toolkit_factory=structure_feature_facade,
        method="featurize_structures",
        summary=(
            "Compute ML-ready 3D descriptors (SASA/RSA, radius of gyration, "
            "secondary-structure fractions, CA contact stats, pLDDT) from protein "
            "PDB structures; saves per-residue and combined feature CSV artifacts. "
            "Combined table uses the small-molecule feature convention (id column "
            "+ prefixed numeric descriptor columns), so it plugs into the tabular "
            "prediction backends and build_tabular_qsar_dataset."
        ),
        read_only=False,
        open_world=False,
        run_in_worker_process=True,
        worker_timeout_s=900.0,
    ),
    ToolSpec(
        mcp_name="curate_sequence_dataset",
        toolkit_factory=structure_qsar_facade,
        method="curate_sequence_dataset",
        summary=(
            "Curate an uploaded (sequence, activity) CSV into a labels table: "
            "validate/normalize each protein sequence, deduplicate identical "
            "sequences (mean-aggregating regression targets within threshold), "
            "assign a stable structure_id per unique sequence, and save a "
            "[structure_id, sequence, *targets] labels CSV. Protein analogue of "
            "SMILES QSAR curation; feed labels_csv into prepare_structure_qsar_dataset."
        ),
        read_only=False,
        open_world=False,
        run_in_worker_process=True,
        worker_timeout_s=300.0,
    ),
    ToolSpec(
        mcp_name="prepare_structure_qsar_dataset",
        toolkit_factory=structure_qsar_facade,
        method="prepare_structure_qsar_dataset",
        summary=(
            "Fold + featurize a curated labels table into a training-ready QSAR "
            "CSV: fold each sequence (AlphaFold DB / ESMFold), compute desc3d_ 3D "
            "descriptors, and merge them onto the labels table on structure_id. "
            "Returns train_csv + feature_columns + target_columns for "
            "train_qsar_model (LightGBM/TabICL, explicit feature_columns, "
            "smiles_column='structure_id', random split). Slow remote folding step."
        ),
        read_only=False,
        open_world=False,
        run_in_worker_process=True,
        worker_timeout_s=3600.0,
    ),
    ToolSpec(
        mcp_name="predict_sequences",
        toolkit_factory=structure_qsar_facade,
        method="predict_sequences",
        summary=(
            "Fold + featurize raw protein sequences into a prediction-ready feature "
            "CSV keyed on structure_id (AlphaFold DB / ESMFold + desc3d_ 3D "
            "descriptors). Inference counterpart of prepare_structure_qsar_dataset; "
            "hand the returned inference_csv to predict_from_csv(model_id=..., "
            "input_csv=..., smiles_column='structure_id'). Slow remote folding step."
        ),
        read_only=False,
        open_world=False,
        run_in_worker_process=True,
        worker_timeout_s=3600.0,
    ),
    ToolSpec(
        mcp_name="blast_search_sequences",
        toolkit_factory=blast_search_facade,
        method="blast_search_sequences",
        summary=(
            "Search a CSV of sequences against NCBI public databases via online "
            "BLAST (blastp/blastn). Batches are submitted concurrently and cached "
            "locally as raw XML, so re-running skips completed batches. Slow "
            "remote step; NCBI queueing can take minutes."
        ),
        read_only=False,
        open_world=False,
        run_in_worker_process=True,
        worker_timeout_s=3600.0,
    ),
]

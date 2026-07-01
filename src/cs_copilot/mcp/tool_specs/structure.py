"""Structure prediction MCP tool specs."""

from __future__ import annotations

from typing import List

from ..facades.structure_prediction import structure_prediction_facade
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
        open_world=True,
        run_in_worker_process=True,
        worker_timeout_s=1800.0,
    ),
]

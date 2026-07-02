"""desc1d (VHH/antibody 1D sequence) featurization MCP tool specs."""

from __future__ import annotations

from typing import List

from ..tool_adapter import ToolSpec
from .common import factory

_DESC1D = factory(
    "cs_copilot.tools.features.desc1d_sequence_feature_toolkit:Desc1DSequenceFeatureToolkit"
)

_METHODS = [
    ("desc1d_basic_sequence_features", "Compute whole-sequence VHH physicochemical features."),
    ("desc1d_extract_abnumber_cdrs", "Extract AbNumber CDR1/CDR2/CDR3 tables."),
    ("desc1d_extract_biophi_cdrs", "Extract BioPhi-compatible CDR1/CDR2/CDR3 tables."),
    ("desc1d_cdr_physchem_features", "Compute CDR-aware physicochemical features."),
    ("desc1d_isidaseq_features", "Generate ISIDASeq VHH descriptors for one sequence table."),
    ("desc1d_build_sequence_feature_matrix", "Join VHH sequence feature tables into one matrix."),
]

SPECS: List[ToolSpec] = [
    ToolSpec(
        mcp_name=name,
        toolkit_factory=_DESC1D,
        method=name,
        summary=summary,
        read_only=False,
    )
    for name, summary in _METHODS
]

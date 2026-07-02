"""VHH sequence-featurization MCP tool specs."""

from __future__ import annotations

from typing import List

from ..tool_adapter import ToolSpec
from .common import factory

_VHH = factory("cs_copilot.tools.features.vhh_sequence_feature_toolkit:VHHSequenceFeatureToolkit")

_METHODS = [
    ("vhh_basic_sequence_features", "Compute whole-sequence VHH physicochemical features."),
    ("vhh_extract_abnumber_cdrs", "Extract AbNumber CDR1/CDR2/CDR3 tables."),
    ("vhh_extract_biophi_cdrs", "Extract BioPhi-compatible CDR1/CDR2/CDR3 tables."),
    ("vhh_cdr_physchem_features", "Compute CDR-aware physicochemical features."),
    ("vhh_isidaseq_features", "Generate ISIDASeq VHH descriptors for one sequence table."),
    ("vhh_build_sequence_feature_matrix", "Join VHH sequence feature tables into one matrix."),
]

SPECS: List[ToolSpec] = [
    ToolSpec(
        mcp_name=name,
        toolkit_factory=_VHH,
        method=name,
        summary=summary,
        read_only=False,
    )
    for name, summary in _METHODS
]

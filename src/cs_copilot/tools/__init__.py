#!/usr/bin/env python
# coding: utf-8
"""
Cs_copilot Tools Package

This package provides a comprehensive set of tools for cheminformatics analysis,
organized into logical modules for better maintainability and usability.

Modules:
--------
- constants: Configuration values and constants
- utils: Shared utility functions
- pandas_tools: Enhanced pandas integration with S3 support
- databases: Database toolkits including ChEMBL (use ChemblToolkit class)
- gtm_tools: GTM analysis and optimization
- chemistry: Molecular analysis and similarity tools
- visualization: Plotting and visualization tools

Main Classes and Functions:
---------------------------
"""

# Analysis toolkits
from .activity_cliffs import ActivityCliffToolkit
from .analysis import RobustnessAnalysisToolkit
from .chemistry import (
    AutoencoderToolkit,
    BaseChemistryToolkit,
    ChemicalSimilarityToolkit,
    MolecularDesignerToolkit,
    PeptideDesignerToolkit,
    SynPlannerToolkit,
)

# GTM Toolkit
from .chemography.gtm import GTMToolkit
from .chemography.gtm_operations import save_gtm_landscape_plot, save_gtm_plot
from .constants import *  # noqa: F403
from .curation import DatasetCurationToolkit

# ChEMBL toolkit now accessed via ChemblToolkit class
from .databases.chembl import ChemblToolkit
from .databases.hic_mining import HicDataToolkit
from .databases.pubmed import PubmedSearchToolkit
from .features import (
    Desc1DSequenceFeatureToolkit,
    MolecularFeatureToolkit,
    desc1d_basic_sequence_features,
    desc1d_build_sequence_feature_matrix,
    desc1d_cdr_physchem_features,
    desc1d_extract_abnumber_cdrs,
    desc1d_extract_biophi_cdrs,
    desc1d_isidaseq_features,
)

# Import all the main classes and functions for the public API
from .io.pointer_pandas_tools import PointerPandasTools
from .io.report_export import save_markdown_report, save_rich_report
from .io.session_memory import SessionMemoryToolkit
from .io.session_toolkit import SessionToolkit
from .io.skill_toolkit import SkillToolkit

# Backwards compatibility alias
from .io.utils import image_to_base64, safe_file_operation, validate_positive_int
from .prediction import (
    BenchmarkToolkit,
    CatalogRecommendation,
    ChempropBackend,
    EnsembleBackend,
    EnsembleToolkit,
    LightGBMBackend,
    ModelRegistryToolkit,
    PredictionInferenceToolkit,
    PredictionModelCatalog,
    QSARTrainingToolkit,
    TabICLBackend,
    build_default_prediction_backends,
)
from .reporting import QSARReportingToolkit
from .structure import (
    BlastSearchToolkit,
    StructureFeatureToolkit,
    StructurePredictionToolkit,
    StructureQSARToolkit,
)

# Define what gets exported when using "from cs_copilot.tools import *"
__all__ = [
    # Classes
    "PointerPandasTools",
    "SessionToolkit",
    "SessionMemoryToolkit",
    "SkillToolkit",
    "QSARReportingToolkit",
    "GTMToolkit",
    "BaseChemistryToolkit",
    "ChemicalSimilarityToolkit",
    "DatasetCurationToolkit",
    "ActivityCliffToolkit",
    "MolecularFeatureToolkit",
    "Desc1DSequenceFeatureToolkit",
    "AutoencoderToolkit",
    "MolecularDesignerToolkit",
    "PeptideDesignerToolkit",
    "SynPlannerToolkit",
    "ChempropBackend",
    "EnsembleToolkit",
    "EnsembleBackend",
    "LightGBMBackend",
    "BenchmarkToolkit",
    "TabICLBackend",
    "PredictionModelCatalog",
    "ModelRegistryToolkit",
    "PredictionInferenceToolkit",
    "QSARTrainingToolkit",
    "build_default_prediction_backends",
    "CatalogRecommendation",
    "ChemblToolkit",
    "HicDataToolkit",
    "PubmedSearchToolkit",
    "RobustnessAnalysisToolkit",
    "StructurePredictionToolkit",
    "StructureFeatureToolkit",
    "StructureQSARToolkit",
    "BlastSearchToolkit",
    # Visualization functions
    "save_gtm_plot",
    "save_gtm_landscape_plot",
    # Report I/O functions
    "save_markdown_report",
    "save_rich_report",
    # I/O functions
    "image_to_base64",
    # Utility functions
    "validate_positive_int",
    "safe_file_operation",
    "desc1d_basic_sequence_features",
    "desc1d_extract_abnumber_cdrs",
    "desc1d_extract_biophi_cdrs",
    "desc1d_cdr_physchem_features",
    "desc1d_isidaseq_features",
    "desc1d_build_sequence_feature_matrix",
    # Constants (imported via *)
]

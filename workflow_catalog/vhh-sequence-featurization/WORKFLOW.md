# VHH Sequence Featurization

Use this workflow for sequence-only VHH or heavy-chain antibody featurization.

1. Resolve the input CSV and sequence columns.
2. Generate whole-sequence physicochemical descriptors with `desc1d_basic_sequence_features`.
3. Extract AbNumber CDR tables with `desc1d_extract_abnumber_cdrs`.
4. Generate CDR-aware physicochemical descriptors with `desc1d_cdr_physchem_features`.
5. Optionally extract BioPhi-compatible CDRs with `desc1d_extract_biophi_cdrs`.
6. Join selected feature tables with `desc1d_build_sequence_feature_matrix`.


# VHH Sequence Featurization

Use this workflow for sequence-only VHH or heavy-chain antibody featurization.

1. Resolve the input CSV and sequence columns.
2. Generate whole-sequence physicochemical descriptors with `vhh_basic_sequence_features`.
3. Extract AbNumber CDR tables with `vhh_extract_abnumber_cdrs`.
4. Generate CDR-aware physicochemical descriptors with `vhh_cdr_physchem_features`.
5. Optionally extract BioPhi-compatible CDRs with `vhh_extract_biophi_cdrs`.
6. Join selected feature tables with `vhh_build_sequence_feature_matrix`.


# VHH Sequence Featurization

Use this skill when VHH or heavy-chain antibody sequences need sequence-only descriptors for downstream modeling.

## Procedure

1. Load the input CSV and identify the sequence ID and VHH/heavy sequence columns.
2. Run `desc1d_basic_sequence_features` for full-sequence physicochemical descriptors.
3. Run `desc1d_extract_abnumber_cdrs` to generate IMGT/Kabat/Chothia/Martin-or-North CDR tables.
4. Run `desc1d_cdr_physchem_features` on the CDR wide table to compute CDR-local hydrophobicity, charge, aromaticity, and patch features.
5. Optionally run `desc1d_extract_biophi_cdrs` for BioPhi-compatible CDR definitions.
6. Optionally run `desc1d_isidaseq_features` when the local ISIDASeq script is available.
7. Use `desc1d_build_sequence_feature_matrix` to join feature CSVs into a modeling matrix.

## Expected Outputs

- Basic whole-sequence feature CSV.
- AbNumber and optional BioPhi-compatible CDR long/wide CSVs.
- CDR-aware physicochemical feature CSV.
- Optional ISIDASeq feature matrix.
- One joined sequence-feature matrix for downstream ML.

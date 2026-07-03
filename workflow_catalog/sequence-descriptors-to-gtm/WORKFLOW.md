# Sequence Descriptors To GTM

Use this workflow to visualize protein / VHH / antibody sequences on a GTM using sequence
descriptors instead of SMILES, producing one density map per descriptor type for comparison.

1. Load the sequence CSV and identify the sequence-id and amino-acid `sequence` columns.
2. For each descriptor type, compute a `desc1d_` feature matrix:
   - `desc1d_basic_sequence_features` for whole-sequence physicochemistry.
   - `desc1d_extract_abnumber_cdrs` then `desc1d_cdr_physchem_features` for CDR-aware features.
   - Optionally `desc1d_isidaseq_features` when the local ISIDASeq script is available.
3. Build a GTM per matrix with `gtm_from_feature_matrix` using `feature_prefix='desc1d_'`; identifier
   and metadata columns are preserved for coloring but never used as descriptors.
4. Render each map with `gtm_save_feature_plot`, coloring points by a `desc1d_` property when no
   activity labels exist (do not fabricate an activity landscape).
5. Report how the sequence topology differs across descriptor types.

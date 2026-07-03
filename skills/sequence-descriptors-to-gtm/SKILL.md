# Sequence Descriptors To GTM

Use this skill when the user wants to visualize protein / VHH / antibody sequences on a GTM map
using sequence descriptors (not SMILES). It builds one GTM density map per descriptor type so the
sequence topology can be compared across descriptor sets.

## Procedure

1. Load the input CSV and identify the sequence-id and amino-acid `sequence` columns.
2. For each requested descriptor type, compute a `desc1d_` feature matrix:
   - Basic physicochemistry: `desc1d_basic_sequence_features`.
   - CDR-aware: `desc1d_extract_abnumber_cdrs`, then `desc1d_cdr_physchem_features` on the CDR wide table.
   - Optional ISIDASeq fragments (needs the local ISIDASeq script): `desc1d_isidaseq_features`.
3. For each matrix, build a GTM with `gtm_from_feature_matrix` (`feature_prefix='desc1d_'`); only
   `desc1d_` columns become descriptors, while `sequence_id` and metadata are preserved for coloring.
4. Render the map with `gtm_save_feature_plot`, using `color_by=<a desc1d_ property column>` (e.g. a
   CDR length or hydrophobicity) when there are no activity labels.
5. Repeat per descriptor type and summarize how the maps differ.

## Expected Outputs

- One `desc1d_` feature matrix CSV per descriptor type.
- One GTM density map (PNG + HTML) per descriptor type, points colored by a descriptor property.

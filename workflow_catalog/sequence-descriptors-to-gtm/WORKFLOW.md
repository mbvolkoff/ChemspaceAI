# Sequence Descriptors To GTM

Use this workflow to visualize protein / VHH / antibody sequences on a GTM using sequence
descriptors instead of SMILES, producing one density map per descriptor type for comparison.

1. Confirm the input is a CSV of amino-acid sequences (a `Sequence`/`sequence` column, no SMILES).
2. For each descriptor type, call `gtm_visualize_sequences(input_csv, descriptor_type=...)`. It reads
   the sequences (sequence/id columns auto-detected), computes the desc1d descriptors, builds the GTM,
   and saves a density map colored by a descriptor property — all in one call:
   - `descriptor_type="basic"` for whole-sequence physicochemistry.
   - `descriptor_type="cdr"` for CDR-aware physicochemistry.
   - `descriptor_type="isidaseq"` when the local ISIDASeq script is available.
3. Do NOT use `gtm_optimization` for sequence CSVs (it standardizes SMILES and will fail).
4. Report how the sequence topology differs across descriptor types. The saved maps register as
   reportable figures for the Report Generator.

Granular tools (`desc1d_*`, `gtm_from_feature_matrix`, `gtm_save_feature_plot`) are available if the
intermediate feature matrix must be inspected or reused.

# Sequence Descriptors To GTM

Use this skill when the user wants to visualize protein / VHH / antibody sequences on a GTM map
using sequence descriptors (not SMILES) — e.g. "show / map / visualize these sequences on a GTM".

## Procedure

The fast path is a single tool call per descriptor type:

- `gtm_visualize_sequences(input_csv, descriptor_type="basic", color_by=<optional desc1d_ column>)`
  reads the amino-acid sequences from the CSV (the sequence and id columns are auto-detected, e.g.
  `Sequence`, `sequence-id`), computes the desc1d descriptors, builds the GTM, and saves the density
  map with the sequences projected and colored by a descriptor property. No SMILES column is needed.

Call it once per descriptor type to compare the sequence topology:
- `descriptor_type="basic"` — whole-sequence physicochemistry (no extra deps).
- `descriptor_type="cdr"` — AbNumber CDR extraction + CDR-aware physicochemistry.
- `descriptor_type="isidaseq"` — ISIDASeq fragment descriptors (needs the local ISIDASeq script).

Do NOT use `gtm_optimization` for sequence CSVs — it standardizes SMILES and will fail on sequences.

The granular tools (`desc1d_*`, `gtm_from_feature_matrix`, `gtm_save_feature_plot`) remain available
if you need to inspect or reuse the intermediate feature matrix.

## Expected Outputs

- One GTM density map (PNG + HTML) per descriptor type, points colored by a descriptor property.
- The saved maps register as reportable figures, so the Report Generator can embed them.

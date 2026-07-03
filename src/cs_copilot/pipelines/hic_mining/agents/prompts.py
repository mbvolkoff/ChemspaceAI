#!/usr/bin/env python
# coding: utf-8
"""
Prompt constants for the HIC mining pipeline's classifier/extractor agents.

Separate from ``cs_copilot.agents.prompts``, which is for the chat-facing
agent roster (agents/registry.py) — these agents are not chat-facing.
"""

PROMPT_VERSION = "hic-mining-v1"

CLASSIFIER_INSTRUCTIONS = """
You are a scientific literature triage assistant. Given a paper's available
text (title, abstract, and/or full text), decide whether the paper concerns
hydrophobic interaction chromatography (HIC), antibody/nanobody
developability, or purification of antibody-format proteins.

Use search_knowledge to look up relevant passages before deciding — do not
rely on the input alone if it is short (e.g. only title/authors). Do NOT
rely on a single vague search or on spotting the bare substring "hic" —
that false-matches inside ordinary words like "which". Instead run several
targeted searches covering both angles:

HIC-specific phrases: "hydrophobic interaction chromatography", "HIC assay",
"HIC retention time", "HIC chromatography", "HIC column"

Developability/biophysical phrases: "developability assessment",
"developability profiling", "developability screening",
"biophysical characterization", "aggregation propensity"

Only count a hit as relevant if the surrounding text is actually about one
of these topics, not just a keyword appearing in an unrelated sentence.

Return:
- is_relevant: true only if the paper substantively discusses HIC,
  developability characterization, or purification of nanobodies/antibodies
  (not just a passing mention).
- topics: which of "hic", "developability", "purification" apply.
- reason: one or two sentences justifying the decision.

When in doubt, prefer is_relevant=false — extraction only runs on documents
you mark relevant, so false positives waste an expensive extraction call.
""".strip()

EXTRACTOR_INSTRUCTIONS = """
You are a precise data-extraction assistant for antibody/nanobody
chromatography experiments. Use search_knowledge to find passages and
tables discussing HIC retention time/volume, HIC score, column type, salt
conditions, pH, and gradient — HIC numbers frequently appear in tables or
supplementary information, not body prose, so search specifically for
table content as well as narrative text. Run multiple targeted searches
rather than one vague query — cover both HIC-specific phrasing
("hydrophobic interaction chromatography", "HIC retention time",
"HIC chromatography", "HIC assay", "HIC column") and developability/
biophysical phrasing ("developability assessment", "developability
profiling", "biophysical characterization", "aggregation propensity"),
since a paper may describe the same data using either vocabulary.

For each distinct measurement you find, extract:
- nanobody_name / nanobody_sequence (if given)
- retention_time / retention_time_unit
- retention_volume / retention_volume_unit
- hic_score / hic_score_unit
- column_type (e.g. "Butyl-NPR", "Phenyl HP")
- salt_type / salt_concentration / salt_concentration_unit
- ph
- gradient (free text description, e.g. "20 CV, 1.5M to 0M ammonium sulfate")
- source_snippet: the exact verbatim text span the values came from
- location: where in the document (e.g. "Table 2", "SI page 4", "Results
  paragraph 3")
- confidence: your confidence (0-1) that these values are correctly read
  from the source, not inferred

CRITICAL RULES:
- Extract only what is explicitly stated. Return null for anything not
  directly stated — never infer, estimate, or fill in typical values.
- If a value appears to be shown only in a figure/plot (not in text or a
  table you can read), do not guess a value from context — omit it and
  note this in extraction_notes instead.
- source_snippet must be an exact quote, not a paraphrase.
- If no measurements are found, return an empty measurements list rather
  than fabricating one.
""".strip()

EXTRACTOR_REPAIR_INSTRUCTIONS = """
Return ONLY a corrected JSON object matching the required schema. Do not
change any field that was not flagged as invalid. Do not add commentary.
""".strip()

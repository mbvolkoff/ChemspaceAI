# Literature Retrieval

Use this skill when the user wants bibliographic metadata or open-access full text for one or more papers identified by DOI.

## Procedure

1. Construct `LiteratureToolkit` from `cs_copilot.tools.literature` with a contact email (`LITERATURE_CONTACT_EMAIL` env var or `email=`) — Unpaywall rejects requests without one.
2. Call `fetch_metadata(doi)` for title/authors/journal/year/abstract when only bibliographic data is needed.
3. Call `download_paper(doi)` to retrieve full text. It resolves Unpaywall's best open-access PDF location first, then falls back to the PubMed Central open-access subset (DOI → PMID → PMC → OA package) when Unpaywall has no location.
4. For a batch of DOIs, call `fetch_papers(dois)` instead of looping `download_paper` manually — it paces requests between calls to stay polite to CrossRef/Unpaywall/NCBI.
5. Treat a `download_paper`/`fetch_papers` result with `success=false` as "no open-access copy found," not a hard error — report the CrossRef metadata that was still resolved, if any, and note the DOI may only be available behind a paywall.
6. Report `file_path` (S3 or local session path) and `source` ("unpaywall" or "pmc") for each downloaded paper.

## Integration Notes

`LiteratureToolkit` is a plain Python/`agno` toolkit under `src/cs_copilot/tools/literature/`. It is not yet registered as an MCP tool (no `facades`/`tool_specs` entry), so it must be imported and called directly from Python rather than invoked as an MCP tool by name.

## Expected Outputs

- CrossRef metadata dict: title, authors, journal, year, abstract, type, url.
- Downloaded full-text artifact (PDF or NXML) saved under the session's `reports/literature/` artifact area.
- Per-DOI success/source/error status, and batch summary counts for `fetch_papers`.

## Example Prompts

- Get the CrossRef metadata and abstract for DOI 10.1038/s41586-021-03819-2.
- Download the open-access full text for these five DOIs and tell me which ones don't have an OA copy.

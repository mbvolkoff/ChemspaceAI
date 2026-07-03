# RAG / Knowledge Architecture

## Goal

Give the multi-agent system a **reusable, domain-agnostic retrieval-augmented
generation (RAG) capability** that:

1. Answers questions grounded in a document corpus, with citations.
2. Ingests documents from three sources — a **manually uploaded corpus** (PDFs),
   **DOI / literature** lookup, and **web search**.
3. Serves two consumers from one Chainlit UI: a first-class **Research agent**
   (member of the main `cs_copilot` team) and, **supplementary to QSARIA report
   generation**, a read-only retrieval surface the report step can pull from.

This generalizes machinery that today is hardwired to the HIC mining pipeline
(`pipelines/hic_mining/`) so it works for any corpus, not just nanobody papers.

## Non-goals

- Replacing the HIC mining pipeline. HIC keeps its own persistent corpus; it
  becomes *one caller* of the shared core.
- A new vector database. We reuse the existing `hic-postgres` (pgvector)
  service and local FastEmbed embeddings — no new infra, no new API key.

## What already exists (reuse, don't rebuild)

| Capability | Location | Notes |
|---|---|---|
| PDF/XML → text + tables | `pipelines/hic_mining/extraction/pdf_extract.py` | pypdf + pdfplumber; largely domain-agnostic |
| Text chunking | `pipelines/hic_mining/extraction/chunking.py` | character-based, dependency-free |
| Vector store (PgVector + FastEmbed) | `pipelines/hic_mining/agents/knowledge.py` `build_hic_knowledge()` | hardcoded to table `ai.hic_document_chunks` |
| Postgres DSN / engine | `pipelines/hic_mining/db/engine.py` | `postgresql+psycopg` (v3) driver |
| DOI / Crossref / PMC retrieval | `tools/literature/` (`LiteratureToolkit`) | **on `literature-agent` branch — not yet merged** |
| Web search + article extract | `exa-py`, `newspaper4k` | deps present, currently **unused** |
| pgvector Postgres service | `docker-compose.yml` (`hic-postgres`) | shared |
| Report consumer | `qsar_report` agent + `QSARReportingToolkit` | the supplementary-RAG target |

## Architecture

```
                        ┌───────────────────────────────────────────────┐
 INGESTION SOURCES      │        cs_copilot/knowledge/  (shared core)     │   RETRIEVAL
 ─────────────────      │  KnowledgeStore(namespace)                      │   ─────────
 ① manual upload  ─────▶│    └─ Agno Knowledge(PgVector + FastEmbed)      │◀── search_corpus()
   (Chainlit files)     │  ingest(texts|docs) / search(query)             │
 ② DOI / literature ───▶│  namespaces:                                    │
   (LiteratureToolkit)  │    hic              persistent, mined corpus    │
 ③ web search      ────▶│    session:{thread} uploaded, ephemeral         │
   (Exa + newspaper4k)  │    web:{thread}     fetched pages               │
                        └───────────────────────────────────────────────┘
                                     ▲                     ▲
                                     │                     │
                    ┌────────────────┴────┐      ┌─────────┴────────────────────┐
                    │  Research Agent      │      │  QSARIA report step           │
                    │  (BaseAgentFactory,  │      │  read-only search_corpus()    │
                    │   auto-registered,   │      │  → supplementary citations    │
                    │   main-team member)  │      │  (research_agent as member)   │
                    └──────────────────────┘      └───────────────────────────────┘
```

### Layer 1 — Shared RAG core (`cs_copilot/knowledge/`)

- **`KnowledgeStore(namespace)`** — thin wrapper over Agno
  `Knowledge(PgVector + FastEmbedEmbedder)`, **parameterized by namespace**.
  Namespace maps to a pgvector table (`{namespace}_document_chunks` in schema
  `ai`, sanitized) so corpora stay isolated. Exposes `.as_knowledge()` (for
  attaching to an Agno `Agent`), `.ingest(texts)`, and `.search(query)`.
  Lazy about the DB/model — constructing it never connects; the first
  search/ingest does.
- **`build_hic_knowledge()` is refactored to delegate** to
  `KnowledgeStore(namespace="hic")`, which resolves to the existing
  `ai.hic_document_chunks` table — backward-compatible with already-mined data.
- **`KnowledgeRetrievalToolkit`** — the retrieval surface: `search_corpus(query,
  namespace, max_results)` returning structured hits with source metadata.
  Shared by the Research agent *and* the QSARIA report step.
- Extraction + chunking are lifted into a shared `ingestion/` submodule; the HIC
  pipeline imports them from the new location (its behavior is unchanged).

### Layer 2 — Ingestion adapters (later slice)

A `CorpusIngestionToolkit`, three paths, one store:

- **Upload** — Chainlit `msg.elements` (PDFs) → extract → chunk → embed into
  `session:{thread}`. Run as a background step with a progress message so it
  never blocks the chat turn (mirrors how mining runs detached).
- **DOI / literature** — merge `LiteratureToolkit` from the `literature-agent`
  branch (same cherry-pick flow used for `data-mining-rag`); fetch OA PDFs by
  DOI/query, then ingest.
- **Web** — `WebSearchToolkit` over `exa-py` (search) + `newspaper4k` (extract);
  ingest pages into `web:{thread}` or return snippets directly.

### Layer 3 — The Research agent

`ResearchAgentFactory(BaseAgentFactory)`, `agent_type="research_agent"` →
auto-registered by the registry like every other agent. Attaches a namespaced
`KnowledgeStore.as_knowledge()` (`search_knowledge=True`) plus the ingestion/web
toolkits. Uses the shared `model_config.load_model_from_config()` and is wrapped
by the base factory's MLflow tracking.

### Layer 4 — Consumers

1. **Main-team member** — ad-hoc "search my uploaded papers / look this up."
2. **Supplement QSARIA reporting** — *recommended:* add `research_agent` as a
   **member of the QSAR team**; the report step delegates a "gather supporting
   references" call *before* `qsar_report` drafts, preserving QSARIA's
   "analysis produces data → report renders" separation. *MVP alternative:* add
   the read-only `search_corpus` tool directly to `qsar_report`.

### Layer 5 — Namespacing & lifecycle

- `hic` — persistent (mined).
- `session:{thread}` — uploaded corpus, TTL-cleaned in `on_chat_end`.
- `web:{thread}` — fetched pages, ephemeral.
- Namespace isolation is **load-bearing** — a bug leaks one session's corpus into
  another (or into `hic`). Covered by a dedicated test.

## Open decisions / risks

1. **QSARIA integration style** — research-agent-as-member (recommended) vs.
   tool-on-report-agent (MVP).
2. **Web search key** — Exa needs `EXA_API_KEY`. If avoiding a paid key, use the
   OA/Crossref/PMC sources as the "web" path and skip Exa.
3. **Embedding latency on upload** — background ingestion with progress, not
   inline.
4. **Namespace isolation** — must be tested.
5. **Branch consolidation** — `literature-agent` (and `report-agent`) are
   unmerged; bringing `LiteratureToolkit` in is a cherry-pick.

## Implementation order

1. **Foundation (this PR):** shared `KnowledgeStore` + `KnowledgeRetrievalToolkit`;
   refactor `build_hic_knowledge` to delegate; generalized `research_agent`
   (registry + main-team member). No behavior change to HIC.
2. Ingestion: upload path + Chainlit wiring.
3. Merge `LiteratureToolkit`; DOI ingestion.
4. `WebSearchToolkit` (Exa/newspaper).
5. QSARIA supplement wiring (research_agent as QSAR-team member).

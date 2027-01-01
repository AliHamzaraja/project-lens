# PDF retrieval settings

Open a PDF or select several PDFs, then expand **Retrieval settings** below
the source card. The panel applies to new Ask questions, follow-up lookups
and Compare batches in this tab. A batch keeps its original settings.
Reload the page or use **Reset to defaults** to restore server settings.
Older chats are left intact. The sample notes demo uses its own search.

- **Keyword search** chooses TF-IDF or BM25. The second sparse index is built
  on demand and shares the PDF text and existing dense embeddings.
- **Fusion** chooses weighted scores or reciprocal rank fusion (RRF).
  Without EMBED_MODEL, keyword search runs alone and fusion is disabled.
- **Ranking** offers baseline interleaving, coverage, a cross-encoder or
  evidence-aware reranking. Neural modes need sentence-transformers and
  RERANK_MODEL pointing to a local model directory accessible to the server.
  The panel checks configuration. Actual model loading happens at ranking
  time and can still fail with missing or invalid model files.
  A Docker server needs the dependencies and model inside the container.

The default environment uses TF-IDF, weighted fusion when embeddings are
enabled, and coverage. Existing server overrides are honored. When a
configured neural default is unavailable the panel selects coverage.

GET /retrieval-options returns defaults and availability flags. PDF requests
to /ask, /chat and /compare accept an optional retrieval object, for example
`{"lexical":"bm25","fusion":"rrf","rank":"evidence"}`.
Omitting the object preserves the original server behavior. Overrides apply
to that request only. The panel never changes shared environment variables.

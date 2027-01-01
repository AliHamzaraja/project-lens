# Comparing hybrid PDF ranking

Run the four-way comparison with Ollama running and EmbeddingGemma installed.

```bash
python benchmark_lexical.py --embedding embeddinggemma --fusion-grid --output /tmp/lens-fusion.json
```

This runs the hard suite in four fresh processes. Each pairs TF-IDF or BM25 with either the original 55/45 weighted blend or reciprocal rank fusion (RRF). All four use sentence chunks, coverage ranking and the same questions. Add `--suite original` for the smaller suite. Without `--fusion-grid`, the paired script always uses weighted fusion. No chat model runs.

Read the per-run summaries and inspect changes under each lexical scorer. Positive rr_delta means RRF improved the first relevant rank within the top three. Check Recall@3 and all_pages@3 as well, since the first relevant page may only answer part of the question. Inspect unsupported queries separately. A returned hit does not guarantee an answer. Each run measures search time including query embedding. Fixed run order and model warm-up can affect timing.

## How it works

Within each PDF, rank every chunk by lexical score and again by embedding cosine similarity. Rank 1 is best. Equal values share a rank, so a tie for first gives ranks 1, 1, 3. Each list contributes 1 / (60 + rank). The app scales the sum by 61 / 2 so a double first ranks at 1. The displayed score is rounded after sorting. It is a relative ranking signal, not confidence, and cannot be compared directly with weighted scores.

If the fused scores tie, prefer the old weighted blend, then original chunk order. Both modes keep the existing lexical eligibility gate, table priority, semantic fallback and per-PDF coverage rules. This isolates ordering. A dense-only hit still cannot join a mixed shortlist if it fails the lexical gate and has no table focus.

## Try it in the app

```bash
LENS_FUSION=rrf LENS_LEXICAL=bm25 EMBED_MODEL=embeddinggemma python -m uvicorn app:app --port 8003
```

The default is LENS_FUSION=weighted. Restart the server when changing modes. RRF applies to hybrid PDF searches only. Keyword-only retrieval and the project notes demo keep their existing behavior. Changing fusion does not require regenerating stored passage embeddings.

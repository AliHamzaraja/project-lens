# Project Lens v2.7.0 — Advanced PDF retrieval and evaluation

Open **Retrieval settings** below a selected PDF to change how Project Lens searches and ranks passages. Ask and Compare share selections within the tab. Reset restores the server defaults. Existing libraries do not need a new upload.

## What changed

- Choose TF-IDF or BM25 for keyword search. With embeddings enabled, combine keyword and semantic results using weighted scores or reciprocal rank fusion (RRF).
- Compare baseline interleaving, coverage, local CPU cross-encoding and evidence-aware ranking. The evidence rule can promote explicitly confirmed causes over suspected explanations. It relies on English phrases and can miss paraphrases.
- Use the standard Docker image for keyword and hybrid search. The optional neural build adds CPU inference with locally mounted MiniLM weights.
- Run paired retrieval and answer benchmarks against four new synthetic reports. The answer scorer now recognizes validated single-page PDF excerpts.

## Why coverage stays the default

On 32 answerable questions in the development suite, evidence-aware ranking increased MRR@3 from 0.8542 to 0.9323 with full Recall@3. On the separate unseen suite, coverage ranked relevant evidence first more often and had lower median latency. Both retrieved all required pages in the top three for 31 of 32 answerable cases.

| Unseen retrieval | Recall@3 | MRR@3 | nDCG@3 | Median | P95 |
|---|---:|---:|---:|---:|---:|
| Coverage | 0.9844 | 0.9688 | 0.9623 | 16.51 ms | 22.90 ms |
| Cross-encoder, three candidates per PDF | 0.9688 | 0.9010 | 0.9080 | 25.58 ms | 30.79 ms |
| Evidence-aware | 0.9844 | 0.9531 | 0.9528 | 23.61 ms | 30.38 ms |

Timings cover search on one local machine over three rounds. Rankings stayed consistent across the repeats. The run used EmbeddingGemma, TF-IDF, weighted fusion and sentence-aware chunks. The cross-encoder control scored up to three candidates per PDF. The UI cross-encoder mode can score ten.

## Answer evaluation

Each model and rank combination received 32 answerable and eight unsupported questions. The app used all returned passages. These 160 evaluations used 40 distinct questions.

| Model | Ranking | Generated matches | Verified excerpt matches | Combined | Unsupported abstentions |
|---|---|---:|---:|---:|---:|
| Qwen 2.5 7B | Coverage | 28 | 1 | 29/32 | 7/8 |
| Qwen 2.5 7B | Evidence-aware | 28 | 1 | 29/32 | 8/8 |
| Llama 3.2 3B | Coverage | 15 | 14 | 29/32 | 7/8 |
| Llama 3.2 3B | Evidence-aware | 12 | 14 | 26/32 | 6/8 |

Rescoring the saved outputs recognized 26 previously missed verified excerpts. No answers were regenerated. Automatic checks can accept unsupported context or flag a valid paraphrase. Abstentions reflect application behavior including validation. Review the cited pages before relying on an answer.

## Upgrade

Rebuild the Docker image or update the local checkout. Keep the existing data mount and run only one server per library. The optional neural image requires a trusted local cross-encoder directory and enough memory for its CPU model. The standard image is still the default. No weights ship with either image.

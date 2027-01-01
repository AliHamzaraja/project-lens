# Evidence-aware reranking experiment

Coverage remains the default. To enable the experiment in the app, set
`LENS_RANK=evidence` and `RERANK_MODEL` to the local cross-encoder directory
before starting the server. The benchmark selects the modes internally.

## Reproduce locally

With Ollama serving embeddinggemma and the MiniLM cross-encoder cached, run

```sh
conda activate rag-rerank
export RERANK_MODEL="$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2', local_files_only=True))")"
python -m unittest
python benchmark_rerank.py --evidence --rounds 3 --output /tmp/lens-evidence.json
```

The three modes each take up to three candidates per PDF. Without
`--evidence`, the original comparison includes Cross10 instead of evidence.
Check per-question gains and losses as well as median and p95 search time.

## How it works

After Cross3 ranks the passages, a rule looks for explicit cause questions
where at least one retrieved passage mentions a tentative explanation.
Each PDF represented in the candidates must have exactly one eligible
cause sentence matching the question's topic words. The rule moves those
passages ahead of the rest, preserving relative order within each block.
Ambiguous findings, focused table hits and questions about suspected causes
keep the original order. The rule cannot recover missing candidates.
English wording and exact term matching limit its reach. A sentence can
still be wrong even when it matches these patterns.

## Development replay

Replaying three saved Cross3 rankings from the hard suite changed Q13
and Q31 in each round. On Q13 the relevant page moved from second to first.
On Q31 Summit page 6 moved from fourth to second.

| Metric | Cross3 | Evidence replay |
| --- | ---: | ---: |
| Recall@3 | 0.9844 | 1.0000 |
| MRR@3 | 0.9167 | 0.9323 |
| nDCG@3 | 0.9262 | 0.9498 |
| All required pages in top three | 31/32 | 32/32 |

These cases informed the rule. Evaluate unseen reports before changing
defaults. Replay measures ranking only. It does not measure fresh latency,
generated answer quality or abstention on the eight unsupported questions.

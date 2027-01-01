# Unseen retrieval evaluation

Use this synthetic set once as a held-out check of the frozen v2.7 ranking
rules. Keep the first live JSON report and record the commit. If you tune
on these cases, treat them as development data from then on.

The harness builds four eight-page PDFs in memory. Linden and Rowan cover
cold storage incidents. Juniper and Kestrel cover observatory operations.
Cases 1–24 require one page, 25–32 require one page per report, and 33–40
have no supported answer. Repeated numbers across reports test attribution.
The subject matter is new, but some question forms intentionally resemble
the hard suite. This is a small synthetic check of transfer.

With Ollama running, embeddinggemma installed and RERANK_MODEL set to the
local MiniLM directory, run

```sh
python benchmark_rerank.py --suite unseen --evidence --rounds 3 --output /tmp/lens-unseen.json
```

Compare modes on the same questions. Check lost pages and first relevant
ranks individually, especially for rejected explanations and multi-report
questions. Count 32 answerable questions once per mode. Repeats measure
stability and timing. A hit for an unsupported question does not show
whether an answer model would abstain. This command runs retrieval only.

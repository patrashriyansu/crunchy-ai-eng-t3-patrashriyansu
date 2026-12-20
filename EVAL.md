# Evaluation

The evaluation set contains 30 answerable questions and 10 unanswerable questions. Document hit rate checks whether the expected module occurs in the top three retrieved chunks. Answer quality is a case-insensitive expected-symbol match. This metric can reward a wrong explanation that mentions the right symbol.

| Prompt | Hit rate | Answer keyword rate | p50 | p95 |
|---|---:|---:|---:|---:|
| v1 | 96.7% | 60.0% | 1.90 s | 2.20 s |
| v2 | 96.7% | 50.0% | 2.04 s | 2.59 s |
| v3 | 96.7% | 50.0% | 2.69 s | 3.73 s |

The unanswerable decline rate was 100% (10/10). The three runs used SmolLM2-135M-Instruct on CPU with MiniLM embeddings. No paid API was called. Marginal API cost was USD 0 per query. The run measured 90 answerable queries across the three versions. Timing includes local retrieval and generation and excludes initial model loading.

The small generator frequently misses exact names despite good retrieval. The later prompts did not improve the keyword metric. The refusal rule is a narrow keyword heuristic and can miss unsupported requests. Raw answers and timings are in `results.json`.

The personal-information filter was expanded after the initial run and the ten negative questions were rerun. This small test does not establish general refusal reliability.

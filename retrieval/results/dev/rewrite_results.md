# Exploratory: query rewrites (PREREG amendment 2), 2021 dev only

| Pipeline | nDCG@10 | P@10 | MRR | R@100 | Excluded share@10 | ms/query | p vs BM25 (nDCG@10) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llm:rrf(bm25+dense_crit@0.0)+filter+rerank=medcpt(llm)` | 0.535 | 0.437 | 0.649 | 0.448 | 0.350 | 338 | 0.0001 |
| `llm_dx:rrf(bm25+dense_crit@0.0)+filter+rerank=medcpt(llm_dx)` | 0.535 | 0.429 | 0.617 | 0.418 | 0.387 | 524 | 0.0001 |
| `llm:rrf(bm25+dense_crit@0.0)+filter` | 0.525 | 0.420 | 0.689 | 0.448 | 0.356 | 47 | 0.0001 |
| `llm_dx:rrf(bm25+dense_crit@0.0)+filter` | 0.521 | 0.415 | 0.627 | 0.418 | 0.377 | 559 | 0.0001 |
| `llm:dense_crit@0.0+filter` | 0.516 | 0.421 | 0.680 | 0.436 | 0.324 | 41 | 0.0001 |
| `llm_dx:dense_crit@0.0+filter` | 0.491 | 0.397 | 0.617 | 0.400 | 0.367 | 32 | 0.0003 |
| `llm_sym:rrf(bm25+dense_crit@0.0)+filter+rerank=medcpt(llm_sym)` | 0.426 | 0.344 | 0.546 | 0.309 | 0.382 | 1074 | 0.0676 |
| `llm_sym:rrf(bm25+dense_crit@0.0)+filter` | 0.395 | 0.303 | 0.520 | 0.309 | 0.419 | 811 | 0.2544 |
| `llm_sym:dense_crit@0.0+filter` | 0.361 | 0.284 | 0.490 | 0.303 | 0.394 | 32 | 0.7185 |
| `note:bm25` | 0.346 | 0.223 | 0.426 | 0.199 | 0.591 | 169 |  |

- Full pipeline, llm_sym vs frozen llm: mean paired difference -0.109 nDCG@10 over 75 topics, randomisation p = 0.0040; better on 29, worse on 44.
- Full pipeline, llm_dx vs frozen llm: mean paired difference -0.000 nDCG@10 over 75 topics, randomisation p = 0.9988; better on 38, worse on 37.
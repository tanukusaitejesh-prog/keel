# Test results: TREC CT 2022 (50 topics), run once

Ranking universe: 26585 judged trials. ms/query: warm, median (`python -m trialmatch.run latency`).

| Pipeline | nDCG@10 | P@10 | MRR | R@100 | Excluded share@10 | ms/query | p vs BM25 (nDCG@10) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llm:rrf(bm25+dense_crit@0.0)+filter+rerank=medcpt(llm)` | 0.615 | 0.560 | 0.713 | 0.491 | 0.217 | 344 | 0.0001 |
| `note:dense_crit@0.0` | 0.429 | 0.352 | 0.542 | 0.321 | 0.344 | 35 | 0.0009 |
| `note:dense_pass` | 0.424 | 0.342 | 0.536 | 0.294 | 0.396 | 29 | 0.0010 |
| `note:bm25` | 0.281 | 0.212 | 0.418 | 0.199 | 0.452 | 2 |  |

```json
{
 "H1_delta_nDCG@10": 0.33475346840319253,
 "H1_topics": 50,
 "H1_p": 9.999000099990002e-05,
 "H1_pass": true,
 "H2_delta_excluded_share_paired": -0.0064935064935064905,
 "H2_topics": 44,
 "H2_p": 0.6178382161783822,
 "H2_supported": false
}
```
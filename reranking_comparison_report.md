# Cross-Encoder Reranking: Before vs After

This report compares hybrid FAISS + BM25 retrieval without reranking against the optimized version with Cross-Encoder reranking.

## 1. Summary metrics

| Strategy | Precision Before | Precision After | Recall Before | Recall After | MRR Before | MRR After |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 0.340 | 0.340 | 1.000 | 1.000 | 0.950 | 1.000 |
| markdown | 0.420 | 0.420 | 1.000 | 1.000 | 1.000 | 1.000 |
| recursive | 0.320 | 0.320 | 1.000 | 1.000 | 1.000 | 1.000 |
| semantic | 0.200 | 0.200 | 1.000 | 1.000 | 1.000 | 0.950 |
| token | 0.220 | 0.220 | 1.000 | 1.000 | 0.900 | 0.950 |

## 2. Ranking changes

- Questions compared: 50
- Rankings changed: 29
- Percentage of rankings changed: 58.00%

A changed ranking means the order of retrieved chunk IDs was different. It does not automatically mean relevance improved.

## 3. Retrieval latency

| Measurement | Before (ms) | After (ms) |
|---|---:|---:|
| Average | 1147.91 | 1413.15 |
| Median | 1122.74 | 1213.92 |

Note: The first Cross-Encoder retrieval may include model initialization time. The median helps show typical per-question latency, while the average includes initialization overhead.

## 4. Per-strategy ranking and latency details

| Strategy | Changed / Total | Average Before (ms) | Average After (ms) | Median Before (ms) | Median After (ms) |
|---|---:|---:|---:|---:|---:|
| fixed | 7 / 10 | 1125.36 | 2120.66 | 1125.07 | 1247.78 |
| markdown | 10 / 10 | 1159.22 | 1169.98 | 1138.46 | 1149.91 |
| recursive | 10 / 10 | 1110.21 | 1317.43 | 1108.12 | 1294.01 |
| semantic | 1 / 10 | 1216.20 | 1193.23 | 1142.73 | 1203.32 |
| token | 1 / 10 | 1128.55 | 1264.45 | 1124.69 | 1244.74 |

## 5. Interpretation

- Precision@5 measures the precision metric used by this project's benchmark.
- Recall@5 measures the fraction of expected relevant sections retrieved.
- MRR@5 measures how highly the first relevant result appears in the ranking.
- Ranking changes show that reranking altered retrieval order, not necessarily that every change was beneficial.
- Results are preliminary because this benchmark uses a small sample document and a limited question set.

## 6. Experimental conclusion

Cross-Encoder reranking is implemented as an optional second-stage ranking component after hybrid retrieval. Its effectiveness should be evaluated using larger documents and manually verified relevance labels before making broad performance claims.

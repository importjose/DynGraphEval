# Existing TGAT inactivity analysis

Primary table: Online Recency on strict test-time novelty labels.

Comparison: `original_tgat` minus `zero_time_tgat`.

| Source inactivity | Stratum | Eligible | original_tgat | zero_time_tgat | MRR difference | Hits@1 difference |
|---|---:|---:|---:|---:|---:|---:|
| under_1h | explore | 413 | 0.2300 | 0.2338 | -0.0038 | -0.0169 |
| under_1h | return | 10252 | 0.8756 | 0.7245 | 0.1511 | 0.2246 |
| 1h_to_1d | explore | 414 | 0.3026 | 0.2692 | 0.0334 | 0.0266 |
| 1h_to_1d | return | 2591 | 0.6406 | 0.6206 | 0.0200 | 0.0320 |
| 1d_to_1w | explore | 492 | 0.3977 | 0.3800 | 0.0178 | 0.0305 |
| 1d_to_1w | return | 930 | 0.6621 | 0.6356 | 0.0265 | 0.0312 |
| 1w_plus | explore | 325 | 0.6192 | 0.5810 | 0.0382 | 0.0677 |
| 1w_plus | return | 108 | 0.7003 | 0.7186 | -0.0183 | -0.0463 |
| no_source_history | explore | 0 | — | — | — | — |
| no_source_history | return | 0 | — | — | — | — |

## Interpretation constraints

- Cells with no Recency candidate are excluded from Recency MRR but remain in Standard MRR.
- Candidate sets and eligibility are verified identical across models.
- This is exploratory seed-0 analysis on an already inspected test set.
- Zero time output removes explicit encoder output, not every temporal signal.

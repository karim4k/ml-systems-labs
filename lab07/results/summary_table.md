| Pillar | Metric | Baseline | Global 90% | Layer-wise 90% | Structured 50% | Student plain | Student distilled |
|---|---|---|---|---|---|---|---|
| Data | Training images x epochs | 55,000 x 5 | 55,000 x 5+3 | 55,000 x 5+3 | 55,000 x 5+3 | 55,000 x 10 | 55,000 x 10 |
| Data | Extra signal used | hard labels only | hard labels only | hard labels only | hard labels only | hard labels only | teacher soft labels |
| Model | Test accuracy | 0.9180 | 0.9194 | 0.8951 | 0.9178 | 0.9088 | 0.9087 |
| Model | Parameters (stored) | 997,434 | 997,434 | 997,434 | 476,474 | 105,866 | 105,866 |
| Model | Non-zero parameters | 997,434 | 100,084 | 100,085 | 476,474 | 105,866 | 105,866 |
| Model | Size dense float32 (KB) | 3899 | 3899 | 3899 | 1864 | 417 | 417 |
| Model | Size CSR int32 (KB) | 7798 | 787 | 787 | 3728 | n/a | n/a |
| Compute | MACs / image (dense kernels) | 8.36 M | 8.36 M | 8.36 M | 2.37 M | 1.12 M | 1.12 M |
| Compute | MACs / image (ideal sparse) | 8.36 M | 2.80 M | 0.84 M | 2.37 M | 1.12 M | 1.12 M |
| Compute | Latency batch 1 (ms) | 1.375 | 1.339 | 1.525 | 1.186 | 0.989 | 0.977 |
| Compute | Latency batch 128 (ms) | 26.28 | 26.53 | 25.81 | 12.02 | 9.73 | 9.81 |
| Compute | Total training time (s) | 166 | 224 | 227 | 213 | 341 | 466 |
| Energy | Est. energy / image, measured time x 15 W (mJ) | 3.080 | 3.109 | 3.024 | 1.409 | 1.140 | 1.150 |
| Energy | Est. compute energy / image, nonzero MACs x 4.6 pJ (uJ) | 38.4 | 12.9 | 3.8 | 10.9 | 5.1 | 5.1 |
| Energy | Est. training energy, time x 15 W (kJ) | 2.49 | 3.37 | 3.41 | 3.19 | 5.12 | 6.99 |

Energy rows are estimates, not measurements: 15 W is an assumed CPU power and 4.6 pJ/MAC an assumed per-operation cost that ignores memory traffic.

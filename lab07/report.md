# Lab 7: Compression, pruning and distillation

## Goal

Compress an oversized CNN trained on Fashion-MNIST in two ways: by magnitude pruning (global, layer-wise and structured) and by knowledge distillation into a small student. Then compare the baseline, pruned and distilled models on accuracy, size, latency, compute and energy, and separate the *storage* savings from the *real latency* savings (Reddi Ch. 9, Ch. 10 §10.3 and §10.4).

## Method

- **Data:** Fashion-MNIST, normalised with (0.2860, 0.3530), split 55k train, 5k validation and 10k test (as in Lab 3), batch 128, seed 42 everywhere. The shuffle order is re-seeded before every training run, so all runs see the batches in the same order.
- **Baseline / teacher (`BigCNN`):** conv 32, 64 and 128 filters (3x3, ReLU, two max-pools) followed by fc 6272→144→10. It has **997,434 parameters**, about 90% of them in `fc1`. Trained with Adam (lr 1e-3) for 5 epochs.
- **Unstructured magnitude pruning:** pruned the weights of all conv and linear layers (not the biases) at sparsity 0, 0.25, 0.5, 0.75, 0.9 and 0.95.
  - *Global:* one |w| threshold for the whole network.
  - *Layer-wise:* the same sparsity inside every layer.
  - Each pruned model starts from the trained baseline and is fine-tuned for 3 epochs (Adam 1e-3). The mask is fixed: pruned weights are set back to zero after every optimizer step.
- **Structured pruning:** in every conv layer, removed the 10%, 25% or 50% of filters with the smallest L2 norm. The network was then *rebuilt* as a smaller dense model (the next layer's input channels and the matching `fc1` columns were removed too) and fine-tuned for 3 epochs.
- **Size:** state_dict saved as dense float32, the same compressed with gzip, and saved as CSR sparse with int64 indices (PyTorch's default) and with int32 indices.
- **Latency:** CPU only (PyTorch used 14 threads), batch 1 and batch 128. Each measurement has a warm-up followed by repeated runs, and we report the median. Models were measured in turn over 5 rounds, and we report the median of the round medians together with the min to max range. Also benchmarked `fc1` alone as a dense matmul vs a CSR sparse matmul.
- **Distillation:** student `SmallCNN` (conv 16 and 32, fc 1568→64→10, **105,866 parameters**). Trained twice for 10 epochs with the same initialisation and batch order: *plain* (cross-entropy only) and *distilled* with
  `loss = 0.5·CE(student, labels) + 0.5·T²·KL`, where T = 4. The teacher is the frozen baseline.
- **Energy:** no power meter was available, so the energy rows are **estimates**: measured time × an assumed 15 W CPU power, and non-zero MACs × an assumed 4.6 pJ per MAC (compute only, no memory traffic).

## Results

### 1. Baseline

| Test acc | Params | File size | MACs / image | Train time (5 epochs) | Latency b1 | Latency b128 |
|---|---|---|---|---|---|---|
| 0.9180 | 997,434 | 3,993,414 B (3.9 MB) | 8.36 M | 166 s | 0.52 ms (baseline run) / 1.37 ms (latency run) | 9.1 ms / 26.3 ms |

The two latency values come from two separate runs of the same model, and they differ by a factor of about 2.5. On this laptop, timing noise is larger than many of the differences between models (see Part 3).

### 2. Pruning: accuracy vs sparsity

![Accuracy vs sparsity](results/sparsity_curves.png)

| Sparsity | Global, before FT | Global, after FT | Layer-wise, before FT | Layer-wise, after FT |
|---|---|---|---|---|
| 0 (control) | 0.9180 | 0.9208 | 0.9180 | 0.9208 |
| 0.25 | 0.9182 | 0.9213 | 0.9060 | 0.9230 |
| 0.50 | 0.9177 | 0.9229 | 0.8030 | 0.9202 |
| 0.75 | 0.9111 | 0.9267 | 0.3703 | 0.9158 |
| 0.90 | 0.8878 | 0.9194 | 0.1907 | 0.8951 |
| 0.95 | 0.8449 | 0.9191 | 0.1290 | 0.8668 |

| Structured (filters removed per conv) | Channels kept | Params | Real param reduction | Before FT | After FT |
|---|---|---|---|---|---|
| 10% | 29 / 58 / 115 | 888,665 | 10.9% | 0.9078 | 0.9222 |
| 25% | 24 / 48 / 96 | 731,194 | 26.7% | 0.8895 | 0.9200 |
| 50% | 16 / 32 / 64 | 476,474 | 52.2% | 0.8431 | 0.9178 |

Observations:
- The fair reference is the **sparsity-0 control (0.9208)**, not the baseline (0.9180), because 3 more epochs of training alone add about 0.3 points. Against the control, global pruning loses almost nothing even at 95% sparsity (0.9191).
- Global pruning chooses on its own where to cut. At 95% it removed 96% of `fc1` but only 12% of `conv1` and 73 to 84% of conv2 and conv3. Layer-wise pruning forces 95% on the small, important conv layers too. Before fine-tuning it collapses at 75% (0.37), and after fine-tuning it ends 5 points below global at 95%.
- Fine-tuning with the mask fixed recovers most of the loss in every case.
- Structured pruning of 50% of the filters (52% fewer parameters) still reaches 0.9178.

### 3. Size and latency

**On-disk size vs sparsity (global masks on the baseline weights):**

| Sparsity | Dense .pt | Dense + gzip | CSR int64 | CSR int32 |
|---|---|---|---|---|
| 0 | 3,899 KB | 3,622 KB | 11,694 KB | 7,798 KB |
| 0.50 | 3,899 KB | 2,126 KB | 5,852 KB | 3,903 KB |
| 0.75 | 3,899 KB | 1,232 KB | 2,931 KB | 1,956 KB |
| 0.90 | 3,899 KB | 656 KB | 1,178 KB | 787 KB |
| 0.95 | 3,899 KB | 446 KB | 594 KB | 398 KB |
| 0.99 | 3,899 KB | 259 KB | 127 KB | 86 KB |

**End-to-end CPU latency (median of 5 rounds, range in brackets):**

| Model | Non-zero params | MACs dense / ideal sparse | Batch 1 (ms) | Batch 128 (ms) |
|---|---|---|---|---|
| Baseline dense | 997,434 | 8.36 M / 8.36 M | 1.37 (0.61–1.55) | 26.3 (8.6–27.5) |
| Global 90%, dense kernels | 100,084 | 8.36 M / 2.80 M | 1.34 (0.60–1.54) | 26.5 (9.1–28.0) |
| Global 90%, fc1 as CSR | 100,084 | 8.36 M / 2.80 M | 1.50 (0.67–1.75) | 26.5 (18.8–29.5) |
| Layer-wise 90%, dense kernels | 100,085 | 8.36 M / 0.84 M | 1.53 (0.87–1.57) | 25.8 (17.7–27.8) |
| Structured 10% (rebuilt) | 888,665 | 6.93 M | 1.53 (1.30–1.55) | 24.7 (24.0–26.8) |
| Structured 25% (rebuilt) | 731,194 | 4.91 M | 1.41 (0.73–1.45) | 18.6 (12.3–20.0) |
| Structured 50% (rebuilt) | 476,474 | 2.37 M | 1.19 (0.71–1.28) | 12.0 (10.7–12.2) |

**`fc1` alone (144×6272), dense matmul vs CSR sparse matmul:**

| Sparsity | Batch 1: dense / CSR (ms) | Speed-up | Batch 128: dense / CSR (ms) | Speed-up |
|---|---|---|---|---|
| 0 | 0.183 / 0.725 | 0.25x | 2.39 / 5.81 | 0.41x |
| 0.50 | 0.167 / 0.467 | 0.36x | 2.40 / 3.22 | 0.74x |
| 0.75 | 0.162 / 0.345 | 0.47x | 2.39 / 1.55 | 1.54x |
| 0.90 | 0.170 / 0.198 | 0.85x | 2.37 / 0.70 | 3.39x |
| 0.95 | 0.164 / 0.224 | 0.73x | 2.43 / 0.49 | 4.95x |
| 0.99 | 0.162 / 0.167 | 0.97x | 2.37 / 0.31 | 7.55x |

**Honest latency analysis:**
- **Unstructured pruning gave no measurable speed-up.** 90% sparse models run as fast as the dense one (26.5 vs 26.3 ms at batch 128, well inside the noise). Dense CPU kernels (GEMM and convolution) multiply every stored value, zeros included. They are tuned for contiguous memory, SIMD registers and cache blocking, so a zero costs exactly as much as any other number. The ideal-sparse MAC count (2.80 M) is only a theoretical figure.
- **Storing the zeros in a sparse format does not help on its own either.** In the micro-benchmark, CSR was *slower* than dense at batch 1 at every sparsity, even 99%. At batch 128 it only wins from about 75% sparsity. CSR has to read an index for every value, accesses memory irregularly and cannot use SIMD well, so it needs very high sparsity to win.
- **Parameters are not where the time goes.** `fc1` holds about 90% of the parameters but only about 0.9 M of the 8.36 M MACs, and about 2.4 ms of the 26 ms at batch 128. The convolutions dominate. Global pruning cuts mostly `fc1`, so even a perfect sparse `fc1` (3.4x faster) changes the full model's time very little, and the end-to-end CSR model was no faster.
- **Structured pruning gives real speed-ups** because the result is a smaller *dense* network. 50% of filters removed means 3.5x fewer MACs, **2.2x lower latency at batch 128** (26.3 → 12.0 ms) and 2.1x smaller on disk. At batch 1 the gain is small (1.37 → 1.19 ms), because fixed per-call overhead dominates such a small amount of work.
- **Storage:** a dense `.pt` file stays 3.9 MB whatever the sparsity, because the zeros are stored too. CSR with int32 indices only breaks even at about 50% sparsity, and with PyTorch's default int64 indices at about 67%. At 90% it is 5x smaller (787 KB). gzip on the dense file also gains a lot (656 KB at 90%).
- **Measurement limits:** one laptop, CPU only, one seed. The spread between rounds was large (for example 8.6 to 27.5 ms for the baseline at batch 128), probably caused by power management or turbo boost and background load. This was not tested. Only differences larger than the spread (like the structured 50% result) should be trusted.

### 4. Distillation: distilled vs plain student

![Distilled vs plain student](results/distill_curves.png)

| Model | Test acc | Params | Size | MACs | Latency b1 | Latency b128 | Train time |
|---|---|---|---|---|---|---|---|
| Teacher (baseline) | 0.9180 | 997,434 | 3,993,414 B | 8.36 M | 1.64 ms | 26.4 ms | 166 s (5 ep) |
| Student, plain | 0.9088 | 105,866 | 426,632 B | 1.12 M | 0.99 ms | 9.73 ms | 341 s (10 ep) |
| Student, distilled (T=4, α=0.5) | 0.9087 | 105,866 | 426,680 B | 1.12 M | 0.98 ms | 9.81 ms | 466 s (10 ep) |

- The student is 9.4x smaller, uses 7.5x fewer MACs and is about 2.7x faster at batch 128 than the teacher. It costs about 0.9 points of accuracy.
- **Distillation did not improve the student in this run:** test accuracy was 0.9087 vs 0.9088. The best validation accuracy was slightly higher with the teacher (0.9128 vs 0.9104), but one seed cannot separate a 0.2-point difference from noise. Possible reasons (not tested): the teacher is only 0.9 points better than the student, so it has little extra "dark knowledge" to pass on; Fashion-MNIST is easy enough that 106k parameters already fit it well; and T and α were fixed by the manual, not tuned.
- Distilled training took 37% longer (466 vs 341 s), because every batch also runs a teacher forward pass.
- The student's training time per epoch (about 34 s) is about the same as the baseline's (about 33 s), even though the student needs 7.5x fewer MACs. A likely reason is that data loading and Python overhead dominate at this size. This was not tested.

### 5. Summary by Ch. 9 efficiency pillars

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

Energy rows are estimates, not measurements. 15 W is an assumed CPU power, and 4.6 pJ/MAC is an assumed per-operation cost (from memory, not verified) that ignores memory traffic. For the pruned models, training time includes the baseline training plus fine-tuning. The student's training time is from scratch.

### Deviations from the manual

- **KL direction:** the manual writes `KL(softmax(student/T) || softmax(teacher/T))`. I used the standard Hinton et al. form, KL(teacher ‖ student), which is what `F.kl_div(log_softmax(student/T), softmax(teacher/T))` computes. All other parts of the loss (α = 0.5, T = 4, the T² factor) follow the manual.
- **Energy** was estimated, not measured, because there was no power meter.
- The students were trained for 10 epochs and the baseline for 5. The manual does not fix the number of epochs.

## Conclusions

*(Draft built from the measured numbers. Rewrite it in your own words before submitting.)*

1. **Sparsity is cheap in accuracy but not automatically in time.** Global magnitude pruning kept accuracy within 0.2 points of the fine-tuned control up to 95% sparsity, clearly better than layer-wise pruning (−5.4 points at 95%). However, 90% unstructured sparsity gave **no latency gain** on CPU, and a sparse CSR format only pays off on disk above about 50% sparsity and in compute above about 75% sparsity at large batch.
2. **Structured pruning and distillation give real savings, because the result is a smaller dense model.** Removing 50% of the filters halved latency at batch 128 with no accuracy loss (0.9178). The 106k-parameter student is 9.4x smaller and about 2.7x faster than the teacher for −0.9 points. In this run the teacher's soft labels did not improve the student (0.9087 vs 0.9088), and they cost 37% more training time.
3. **Efficiency must be judged on all pillars together.** Parameter count, MACs, file size and latency each tell a different story (`fc1` holds 90% of the parameters but very little of the time). The compressed models are cheaper at inference but cost *more* total training compute. Laptop latency measurements are noisy enough that only large, repeated differences should be reported as real.

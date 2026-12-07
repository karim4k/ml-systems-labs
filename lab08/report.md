# Lab 8: Quantization and export

## Goal

Reduce the numerical precision of the Lab 7 Fashion-MNIST models and prepare them for deployment. First, quantize weight tensors by hand at 8, 4 and 2 bits and measure the error. Then apply PyTorch post-training dynamic and static quantization, export to ONNX and check numerical agreement, combine quantization with the Lab 7 pruned and distilled models, and choose a variant for Cloud, Edge, Mobile and TinyML (Reddi Ch. 10 §10.3, §10.4, §10.5, §10.8).

## Method

- **Models:** reused the Lab 7 checkpoints without retraining: the baseline `BigCNN` (997,434 params, test acc 0.9180), the structured-pruned model with 50% of the filters removed and the network rebuilt smaller (476,474 params), and the distilled `SmallCNN` student (105,866 params). For Lab 8 the same architectures were rewritten with `nn.ReLU` modules and `QuantStub`/`DeQuantStub` (identity before quantization), so the Lab 7 weights load unchanged and give the same accuracy.
- **Data:** Fashion-MNIST, the same 55k/5k/10k split, normalisation and seed 42 as Labs 3 and 7. All accuracies are on the 10k test set.
- **Hardware / backend:** Intel CPU (Intel64 Family 6 Model 183, `amd64`), 14 threads, torch 2.3.1+cpu, onnx 1.16.1, onnxruntime 1.18.0. Supported quantized engines: `onednn`, `x86`, `fbgemm`. The script detects the CPU and selects **`fbgemm`** (Intel/AMD). All runs are on the CPU.
- **Manual quantization (Part 1):** symmetric, zero-point 0. For b bits, `qmax = 2^(b-1) − 1` (127, 7, 1), `scale = max|W| / qmax`, `q = clamp(round(W/scale), −qmax, qmax)`, `Ŵ = q·scale`, `MSE = mean((W − Ŵ)²)`. Per-tensor uses one scale for the whole tensor. Per-channel uses one scale for each output channel. Applied to every conv and linear weight tensor, with `conv2.weight` (64×32×3×3, 18,432 values) as the worked example. Also reported SQNR = 10·log10(mean(W²)/MSE), the share of weights rounded to 0, and the packed size (ints + float32 scales). Finally, all weight tensors were replaced by Ŵ and the test accuracy was measured (weight-only quantization, activations stay float).
- **Dynamic quantization (Part 2):** `torch.ao.quantization.quantize_dynamic` on `nn.Linear` with qint8. PyTorch's dynamic quantization does not cover Conv2d, so the three conv layers stay float32.
- **Static quantization (Part 3):** eager mode. Fused conv+ReLU and linear+ReLU, `get_default_qconfig("fbgemm")` (per-channel int8 weights, histogram observer for activations), `prepare`, calibration, `convert`. Calibration used **500 random training images** (never test images). For the calibration question, the model was also calibrated on 500 training images of one class (T-shirt/top) and on 500 Gaussian-noise images, <<blank and tiny: 500 all-black images and only 10 images>>.
- **ONNX (Part 4):** `torch.onnx.export` (opset 17, dynamic batch axis, TorchScript exporter), `onnx.checker.check_model`, then the PyTorch and ONNX Runtime (CPUExecutionProvider) outputs compared on all 10,000 test images: maximum absolute difference of the logits (tolerance 1e-4), argmax agreement and accuracy. Done for the baseline and the distilled student.
- **Size:** bytes of the saved `state_dict` (float and quantized models alike); size of the `.onnx` file for ONNX.
- **Latency:** CPU, batch 1 (100 repeats) and batch 128 (20 repeats) after 10 warm-up runs. The models being compared were measured in turn over 5 rounds, and the table gives the median of the round medians (range in brackets where shown). The same method as Lab 7.

## Results

### 1. Manual quantization error

Worked example, 8-bit per-tensor on `conv2.weight`: max|W| = 0.330310, so scale = 0.330310 / 127 = 0.00260087 and zero-point = 0.

| W | W/scale | q (int8) | Ŵ = q·scale | error |
|---|---|---|---|---|
| −0.049858 | −19.170 | −19 | −0.049416 | −4.42e-04 |
| −0.020726 | −7.969 | −8 | −0.020807 | 8.05e-05 |
| 0.035806 | 13.767 | 14 | 0.036412 | −6.06e-04 |

`conv2.weight` (fp32 size 73,728 B):

| Bits | Scheme | MSE | SQNR (dB) | Max abs error | Weights → 0 | Levels used | Packed bytes |
|---|---|---|---|---|---|---|---|
| 8 | per-tensor | 5.67e-07 | 38.70 | 1.30e-03 | 1.6% | 204 | 18,436 |
| 8 | per-channel | 2.57e-07 | 42.14 | 1.30e-03 | 1.0% | 251 | 18,688 |
| 4 | per-tensor | 1.88e-04 | 13.50 | 2.36e-02 | 29.6% | 15 | 9,220 |
| 4 | per-channel | 8.60e-05 | 16.90 | 2.34e-02 | 19.2% | 15 | 9,472 |
| 2 | per-tensor | 3.81e-03 | 0.43 | 1.65e-01 | 98.2% | 3 | 4,612 |
| 2 | per-channel | 2.88e-03 | 1.65 | 1.62e-01 | 89.1% | 3 | 4,864 |

MSE per-tensor / per-channel for every weight tensor (ratio in brackets):

| Tensor | 8-bit | 4-bit | 2-bit |
|---|---|---|---|
| conv1 | 1.28e-06 / 6.14e-07 (2.1×) | 4.05e-04 / 1.89e-04 (2.1×) | 2.45e-02 / 1.11e-02 (2.2×) |
| conv2 | 5.67e-07 / 2.57e-07 (2.2×) | 1.88e-04 / 8.60e-05 (2.2×) | 3.81e-03 / 2.88e-03 (1.3×) |
| conv3 | 6.42e-07 / 1.83e-07 (3.5×) | 2.13e-04 / 6.04e-05 (3.5×) | 2.50e-03 / 1.94e-03 (1.3×) |
| fc1 | 4.76e-07 / 1.59e-07 (3.0×) | 1.27e-04 / 5.15e-05 (2.5×) | 7.56e-04 / 6.90e-04 (1.1×) |
| fc2 | 4.08e-07 / 2.87e-07 (1.4×) | 1.37e-04 / 9.70e-05 (1.4×) | 4.13e-03 / 3.53e-03 (1.2×) |

Test accuracy with all weights quantized and reconstructed:

| fp32 | 8-bit per-tensor | 8-bit per-channel | 4-bit per-tensor | 4-bit per-channel | 2-bit per-tensor | 2-bit per-channel |
|---|---|---|---|---|---|---|
| 0.9180 | 0.9178 | 0.9180 | 0.9131 | 0.9130 | 0.1134 | 0.2715 |

![Manual quantization error](results/manual_quant.png)

Observations:
- Going from 8 to 4 bits divides the step by 127/7 ≈ 18, and the MSE grows about 330× (≈ 18², as expected for uniform rounding noise of step²/12). SQNR drops from 39 dB to 13.5 dB.
- Per-channel scaling halves to thirds the MSE at 8 and 4 bits. It helps most where channels have very different ranges (conv3, fc1: 3 to 3.5×). At 2 bits it barely helps (1.1 to 1.3×), because with only the levels {−s, 0, +s} and s = max|W|, 89 to 98% of the weights round to 0 in either scheme.
- Accuracy does not follow the MSE closely: 8-bit is lossless, 4-bit loses only 0.5 points, and 2-bit destroys the network (0.11 = chance level for per-tensor). Per-channel at 4 bits had lower MSE but the same accuracy, so a lower MSE did not translate into a measurable accuracy gain here (one run).

### 2. Dynamic quantization (backend fbgemm)

| Model | Test acc | Size | Batch 1 (ms) | Batch 128 (ms) |
|---|---|---|---|---|
| Baseline fp32 | 0.9180 | 3,899 KB | 0.631 (0.610–0.655) | 9.77 (9.18–9.93) |
| Dynamic int8 (Linear only) | 0.9183 | 1,251 KB | 0.765 (0.732–0.785) | 9.25 (8.97–10.59) |

3.1× smaller, accuracy unchanged, but **no speed-up** (0.83× at batch 1, 1.06× at batch 128, inside the noise). Only fc1 and fc2 became int8. They hold about 90% of the parameters, so the file shrinks a lot, but in Lab 7 fc1 accounted for only about 11% of the MACs: the time is spent in the convolutions, which stay float32. Quantizing the activations at run time also adds work at batch 1.

### 3. Static quantization and calibration

| Calibration set (500 images unless stated) | Test acc | Δ vs fp32 | Input scale / zero-point | Input range covered |
|---|---|---|---|---|
| Random training images | 0.9159 | −0.0021 | 0.02230 / 36 | [−0.80, 4.88] |
| One class (T-shirt/top) | 0.9170 | −0.0010 | 0.02230 / 36 | [−0.80, 4.88] |
| Gaussian noise | 0.9169 | −0.0011 | 0.06426 / 63 | [−4.05, 12.34] |
| <<All-black images>> | <<>> | <<>> | <<>> | <<>> |
| <<Only 10 random images>> | <<>> | <<>> | <<>> | <<>> |

| Model | Test acc | Size | Batch 1 (ms) | Batch 128 (ms) |
|---|---|---|---|---|
| Baseline fp32 | 0.9180 | 3,899 KB | 0.631 | 8.71 |
| Static int8 (random calibration) | 0.9159 | 990 KB | 0.403 | 5.01 |

Static quantization makes every layer int8: **3.9× smaller and 1.6× (batch 1) to 1.7× (batch 128) faster**, for −0.2 points.

**Why the calibration subset must represent real data.** Static quantization fixes a scale and zero-point for every activation *before deployment*, from the ranges the observers saw during calibration. At inference nothing is re-measured. If the calibration images are not like the real inputs, the ranges are wrong in one of two ways. If the ranges are too narrow, real activations above them are clipped to the maximum. If they are too wide, the 256 levels are spread over values that never occur, so the step is coarse and small activations lose resolution. Either way the error appears on real data only, after deployment.

What we measured was less dramatic than this argument suggests. One class and even pure noise lost only 0.1 points. The single class produced exactly the same input range as the random images, because every Fashion-MNIST class shares the same black background and the same pixel range. Noise tripled the input step (0.064 vs 0.022), but 8 bits still gave enough resolution for this easy dataset. <<blank / tiny result and sentence>>. The conclusion from this run is that a small, easy, 10-class model is robust to calibration choice at 8 bits. That is not a general rule: models with outlier activations, inputs from a shifted distribution, or lower bit widths are far more sensitive.

### 4. ONNX export and validation

| Model | .onnx size | Max abs diff torch vs ORT (10k images) | Within 1e-4 | Argmax agreement | Acc torch / ORT |
|---|---|---|---|---|---|
| Baseline | 3,898 KB | 9.54e-06 | PASS | 1.0000 | 0.9180 / 0.9180 |
| Distilled | 415 KB | 7.63e-06 | PASS | 1.0000 | 0.9087 / 0.9087 |

| Runtime | Batch 1 (ms) | Batch 128 (ms) |
|---|---|---|
| Baseline, PyTorch | 0.652 (0.629–0.708) | 9.51 (9.17–9.71) |
| Baseline, ONNX Runtime | **0.094** (0.092–0.113) | **3.25** (3.23–3.61) |
| Distilled, PyTorch | 0.379 (0.376–0.452) | 3.21 (3.13–3.41) |
| Distilled, ONNX Runtime | **0.056** (0.052–0.084) | **0.52** (0.46–0.56) |

Both exports pass the 1e-4 check by a factor of about 10. The remaining difference (~1e-5) is float32 rounding from a different order of operations. **ONNX Runtime is 7× faster than eager PyTorch at batch 1 and 3 to 6× faster at batch 128 for the same float32 model.** At batch 1 the eager PyTorch time is mostly per-call Python and dispatcher overhead, which ORT does not have. The ORT gain is larger than any gain from quantization in PyTorch.

An extra attempt to quantize the ONNX model with ORT's `quantize_dynamic` failed on this onnxruntime build: no CPU kernel for the int8 `ConvInteger` node. <<if rerun: quantizing only MatMul/Gemm gave ... KB, acc ...>>

### 5. All variants

Pruned = Lab 7 structured 50% (rebuilt smaller). Static quant uses the same 500 random calibration images. Latency is in PyTorch (eager), backend fbgemm.

| Variant | Params | Test acc | Size (KB) | × smaller | Batch 1 (ms) | Batch 128 (ms) | Speed-up b128 |
|---|---|---|---|---|---|---|---|
| Baseline (fp32) | 997,434 | 0.9180 | 3,899.4 | 1.0 | 0.612 | 9.03 | 1.00 |
| Pruned (fp32) | 476,474 | 0.9178 | 1,864.4 | 2.1 | 0.501 | 3.97 | 2.27 |
| Distilled (fp32) | 105,866 | 0.9087 | 416.2 | 9.4 | 0.376 | 3.18 | 2.84 |
| Dynamic quant | 997,434 | 0.9183 | 1,250.6 | 3.1 | 0.792 | 9.12 | 0.99 |
| Static quant | 997,434 | 0.9159 | 990.4 | 3.9 | 0.414 | 5.02 | 1.80 |
| **Pruned + static quant** | 476,474 | **0.9184** | 479.6 | 8.1 | 0.374 | 2.60 | 3.47 |
| **Distilled + static quant** | 105,866 | 0.9095 | **113.1** | **34.5** | 0.401 | **1.95** | **4.64** |
| Pruned + dynamic quant (extra) | 476,474 | 0.9182 | 538.6 | 7.2 | 0.614 | 3.81 | 2.37 |
| Distilled + dynamic quant (extra) | 105,866 | 0.9093 | 121.8 | 32.0 | 0.462 | 3.11 | 2.90 |

![Accuracy vs latency and size](results/variants.png)

Observations:
- **Compression and quantization stack.** Pruned + static quant is 8.1× smaller and 3.5× faster at batch 128 with no accuracy loss (0.9184 vs 0.9180). Distilled + static quant is 34.5× smaller and 4.6× faster, for −0.85 points.
- The quantized student is slightly *more* accurate than the float student (0.9095 vs 0.9087). The difference is 8 test images out of 10,000, within one-run noise, not a real improvement.
- At batch 1 everything is between 0.37 and 0.8 ms, and quantizing the student made it slightly slower (0.401 vs 0.376 ms): for such a small network the quantize/dequantize steps and call overhead cost as much as the arithmetic saved. Batch 128 shows the real compute differences.
- Dynamic quantization gives size but not speed for a CNN, as in Part 2.

**Deployment choice** (budgets are indicative, from the course's deployment tiers):

| Platform | Choice | Why |
|---|---|---|
| Cloud | Baseline or pruned fp32, served with **ONNX Runtime** | Accuracy matters most and memory is not limited. ORT made the unchanged float model 3× faster at batch 128 (3.25 ms) with identical outputs, with no accuracy cost and no calibration step. Pruned + static quant is the alternative if throughput cost dominates. |
| Edge (gateway, laptop-class CPU) | **Pruned + static int8** | Best accuracy of all variants (0.9184), 480 KB, 3.5× faster at batch 128. Edge devices usually have int8 CPU kernels. |
| Mobile | **Distilled + static int8** | 113 KB and the fastest at batch 128 for −0.85 points. Small download, lowest compute per image, so lower battery use. Pruned + static int8 if the extra 0.9 points matter more than 370 KB. |
| TinyML (microcontroller, ~hundreds of KB flash/RAM) | **Distilled + static int8** | The only variant that fits: 113 KB of weights, full int8 (no float unit needed). It would have to be converted to a microcontroller runtime (e.g. TFLite Micro); activation RAM was not measured here. 2- or 4-bit weights would shrink it further, but Part 1 shows 2-bit is unusable without quantization-aware training. |

## Conclusions

1. **8 bits is free, 4 bits is cheap, 2 bits breaks this model.** Weight-only 8-bit quantization kept 0.9180, 4-bit lost 0.5 points, 2-bit fell to 0.11 to 0.27 because 89 to 98% of the weights became 0. Per-channel scaling cut the MSE 1.4 to 3.5× at 8 and 4 bits but did not change accuracy here, and could not rescue 2 bits.
2. **How you quantize decides whether you get speed.** Dynamic quantization of the Linear layers gave 3.1× smaller but no faster, because the time is in the convolutions. Static quantization of every layer gave 3.9× smaller and 1.7× faster for −0.2 points. Calibration on unrepresentative data (one class, noise) cost only 0.1 points on this easy dataset <<update with blank/tiny>>, so the risk is real but small at 8 bits for this model.
3. **Stacking techniques and choosing the runtime matter more than any single step.** Distilled + static int8 is 34.5× smaller and 4.6× faster for −0.85 points, and pruned + static int8 is 8× smaller and 3.5× faster with no loss. Exporting to ONNX kept outputs within 1e-5 and made the unchanged float model 3 to 7× faster than eager PyTorch. Single run, one laptop, one seed: the latency numbers are noisy (ranges in the tables) and the accuracy differences under ±0.1 points are not significant.

## Individual project milestone

<<Part 6: project name, what was committed (pipeline, baseline model, metrics.json), commit hash>>

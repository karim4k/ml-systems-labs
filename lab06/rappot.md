# Lab 6: Training pipelines and project proposal

## 1. Goal
Turn the Lab 3 CNN training into a reproducible, YAML-driven pipeline with
MLflow tracking, profile where training time goes, study the effect of
workers, batch size, optimizer and scheduler, test gradient accumulation and
checkpoint resume, and write an individual project proposal.

## 2. Method
- Model: the CNN from Lab 3 (best test accuracy there, 0.8912, and only
  20,490 parameters). Fashion-MNIST, 55k train / 5k validation / 10k test,
  seed 42. CPU only.
- Pipeline (src/pipeline.py, src/train.py): one YAML config (config.yaml)
  controls seed, model, epochs, batch size, accumulation, workers,
  optimizer, scheduler and paths. A checkpoint (model, optimizer,
  scheduler, history) is saved after every epoch. MLflow logs the params,
  per-epoch metrics and artifacts (history, config, checkpoint).
  Command: python lab06/src/train.py --config lab06/config.yaml
- Profiling (src/profile_epoch.py): torch.profiler with record_function
  labels for data loading, forward, backward and optimizer step, over one
  epoch for num_workers 0, 1, 2, 4, 8.
- Studies (src/studies.py): each run is a separate process, so peak memory
  (peak RSS of the Python process, sampled every 20 batches) is not
  polluted by earlier runs. Peak memory is a sampled value and may miss
  short spikes.
- Optimizers: Adam lr 0.001 and SGD with momentum 0.9, lr 0.01. These
  learning rates were not tuned.
- MLflow runs are exported to results/mlflow_runs.csv, because the mlruns
  folder is not committed.
- Timings on this laptop vary between runs, so differences of a few percent
  are treated as noise.

## 3. Results

### 3.1 Baseline run (Task 1)
5 epochs, batch 128, Adam lr 0.001, no scheduler.

| Epoch | Train loss | Val acc | Throughput (samples/s) |
|---|---|---|---|
| 1 | 0.5307 | 0.8618 | 4596 |
| 2 | 0.3470 | 0.8704 | 4611 |
| 3 | 0.3072 | 0.8882 | 1707 |
| 4 | 0.2836 | 0.8938 | 1704 |
| 5 | 0.2634 | 0.8978 | 1811 |

Test accuracy: 0.8940 (Lab 3 CNN: 0.8912). Throughput dropped from about
4,600 to about 1,700 samples/s after epoch 2 with identical code, so I think
the machine slowed down (background load or power/thermal limits), but I did
not investigate. MLflow screenshot: <<add screenshot of the MLflow UI>>.

### 3.2 Profile of one epoch (Tasks 2 and 3)
Share of profiled time (data loading + forward + backward + optimizer step):

| Workers | Epoch wall (s) | Data loading | Forward | Backward | Optimizer |
|---|---|---|---|---|---|
| 0 | 294.66 (rerun: 158.18) | 66.2% (rerun 66.7%) | 10.4% | 20.4% | 3.0% |
| 1 | 26.07 | 55.6% | 16.1% | 21.0% | 7.3% |
| 2 | 14.14 | 22.7% | 27.9% | 36.9% | 12.5% |
| 4 | 18.25 | 5.8% | 33.7% | 45.4% | 15.0% |
| 8 | 27.48 | 5.3% | 34.7% | 44.8% | 15.2% |

Plot: results/workers_profile.png. Operator-level table:
results/profile_table_w0.txt.

- With 0 and 1 workers, data loading is the bottleneck (66% and 56%).
- From 2 workers on, compute dominates and backward is the largest share
  (about 45% at 4 and 8 workers). Backward costs more than forward, as
  expected, since it has more matrix products.
- The best wall time was 2 workers (14.1 s). At 4 and 8 workers the wall
  time rose even though the loading share fell. A likely reason is that each
  worker process on Windows must start and import PyTorch, which costs more
  than it saves for such a small model. I did not test this.
- The 0-worker case is an unexplained anomaly: 294.66 s the first time and
  158.18 s on a rerun, with forward and backward also 2-3 times slower than
  in the other runs. I report both and do not know the cause.
- With workers, "data loading" is the time the main process waits for a
  batch. The profiler adds overhead, so I compare shares and wall times, not
  absolute milliseconds. One run per setting.

### 3.3 Batch-size study (Task 4)
5 epochs per run.

<<paste results/batch_study.csv as a table: batch size, median throughput,
peak RSS (MB), final val acc, test acc>>

### 3.4 Schedulers and optimizers (Task 5)
10 epochs per run. Adam lr 0.001, SGD+momentum lr 0.01.

<<paste results/scheduler_optimizer_study.csv: run, optimizer, scheduler,
final train loss, final val acc, test acc>>

Plot: results/scheduler_curves.png.

### 3.5 Gradient accumulation (Task 6)
<<paste results/accumulation_study.csv: batch 256, batch 64 x 4
accumulation, batch 64 without accumulation>>

Plot: results/accumulation_curves.png.

### 3.6 Interrupt and resume (Task 7)
Training for 6 epochs was stopped after epoch 3 and resumed from the
checkpoint (model, optimizer, scheduler and history are restored; the
shuffle seed depends on the epoch).

<<paste results/resume_test.csv: uninterrupted vs resumed loss per epoch>>

Plot: results/resume_curves.png.

## 4. Project proposal (Task 8)
See proposal.md. Student: Karim Kallel, ID 70592. Topic: lead scoring for
phone sales on the UCI Bank Marketing dataset, compressed with distillation,
pruning and int8 quantization to meet latency <= 50 ms and size <= 5 MB.
The dataset is not in the manual's default list, so it needs approval:
<<approved by the professor on (date) / pending>>.

## 5. Conclusions
1. <<Workers: data loading dominated with 0-1 workers and compute from 2
   workers on; best wall time at 2 workers; more workers did not help.
   Add what the batch-size study showed about throughput and memory.>>
2. <<Optimizer and scheduler: which combination reached the best accuracy
   under the 10-epoch budget, and the size of the differences. Use one seed
   only, so do not claim a general winner.>>
3. <<Accumulation and resume: whether batch 64 x 4 tracked batch 256, and
   whether the resumed curve matched the uninterrupted one.>>

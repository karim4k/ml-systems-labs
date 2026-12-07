"""Shared helpers for Lab 8: data, quantization-ready models, backend choice, size and latency.

Everything in Lab 8 runs on the CPU, because PyTorch's int8 kernels (fbgemm / qnnpack) are CPU only.
The models are the same architectures as Lab 7, with the same parameter names, so the Lab 7
checkpoints in lab07/results load directly.
"""
import copy
import io
import os
import platform
import random
import statistics
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import QuantStub, DeQuantStub
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

SEED = 42
RESULTS = os.path.join("lab08", "results")
LAB7 = os.path.join("lab07", "results")
DATA = "data"
CPU = torch.device("cpu")

# channels of the Lab 7 structured-pruning checkpoint (50% of the filters removed, rebuilt smaller)
STRUCT50 = dict(c1=16, c2=32, c3=64)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data
def get_data():
    """Fashion-MNIST split 55k train / 5k val / 10k test, exactly as in Labs 3 and 7."""
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full = datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
    train, val = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(SEED))
    return full, train, val, test


def test_loader():
    return DataLoader(get_data()[3], batch_size=512)


def calibration_loader(n=500, kind="random", seed=SEED):
    """Calibration images, all taken from the TRAINING split (never from the test set).
    kind='random'   : n random training images (the representative subset the manual asks for)
    kind='one_class': n training images of class 0 only (T-shirt/top), a NON-representative subset
    kind='noise'    : n images of pure Gaussian noise, not real data at all
    kind='blank'    : n all-black images (every pixel 0 before normalisation), so activations are tiny
    kind='tiny'     : only 10 random training images instead of n
    """
    full, train, _, _ = get_data()
    g = torch.Generator().manual_seed(seed)
    if kind == "noise":
        x = torch.randn(n, 1, 28, 28, generator=g)
        return DataLoader(torch.utils.data.TensorDataset(x, torch.zeros(n, dtype=torch.long)), batch_size=50)
    if kind == "blank":
        x = torch.full((n, 1, 28, 28), (0 - 0.2860) / 0.3530)
        return DataLoader(torch.utils.data.TensorDataset(x, torch.zeros(n, dtype=torch.long)), batch_size=50)
    if kind == "tiny":
        n = 10
    idx = torch.tensor(train.indices)
    if kind == "one_class":
        idx = idx[full.targets[idx] == 0]
    pick = idx[torch.randperm(len(idx), generator=g)[:n]].tolist()
    return DataLoader(Subset(full, pick), batch_size=50)


# ---------------------------------------------------------------- models
class BigCNN(nn.Module):
    """Lab 7 baseline (997,434 params), written with ReLU modules and Quant/DeQuant stubs.
    Before quantization the stubs do nothing, so this is the same float model as in Lab 7."""

    def __init__(self, c1=32, c2=64, c3=128, hidden=144):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.relu3 = nn.ReLU()
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 10)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = F.max_pool2d(self.relu1(self.conv1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(self.relu2(self.conv2(x)), 2)   # 14 -> 7
        x = self.relu3(self.conv3(x))                    # 7 x 7
        x = torch.flatten(x, 1)
        x = self.fc2(self.relu4(self.fc1(x)))
        return self.dequant(x)

    fuse_list = [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"], ["fc1", "relu4"]]


class SmallCNN(nn.Module):
    """Lab 7 student (105,866 params), same idea."""

    def __init__(self):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = F.max_pool2d(self.relu1(self.conv1(x)), 2)
        x = F.max_pool2d(self.relu2(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        x = self.fc2(self.relu3(self.fc1(x)))
        return self.dequant(x)

    fuse_list = [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]]


def load_lab7(name):
    """name: 'baseline', 'pruned' (structured 50%), 'pruned_global90', 'distilled', 'plain'."""
    files = {"baseline": ("baseline.pt", BigCNN, {}),
             "pruned": ("structured_50.pt", BigCNN, STRUCT50),
             "pruned_global90": ("global_s90.pt", BigCNN, {}),
             "distilled": ("student_distilled.pt", SmallCNN, {}),
             "plain": ("student_plain.pt", SmallCNN, {})}
    fname, cls, kw = files[name]
    path = os.path.join(LAB7, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run this from the repo root, and check that the "
                                f"Lab 7 checkpoints are still in lab07\\results (dir lab07\\results /b).")
    m = cls(**kw)
    m.load_state_dict(torch.load(path, map_location=CPU))
    return m.eval()


# ---------------------------------------------------------------- quantization
def pick_backend():
    """fbgemm for Intel/AMD (x86), qnnpack for ARM (Apple Silicon). Prints what it found."""
    engines = torch.backends.quantized.supported_engines
    machine = platform.machine().lower()
    arm = machine in ("arm64", "aarch64") or machine.startswith("arm")
    want = "qnnpack" if arm else "fbgemm"
    backend = want if want in engines else [e for e in engines if e != "none"][0]
    torch.backends.quantized.engine = backend
    print(f"CPU: {platform.processor() or machine}  machine={machine}  torch {torch.__version__}  "
          f"threads={torch.get_num_threads()}")
    print(f"supported quantized engines: {engines}  ->  using '{backend}'")
    return backend


def dynamic_quant(model):
    """Post-training dynamic quantization: Linear weights stored as int8, activations quantized
    on the fly per batch. Conv layers stay float32 (PyTorch dynamic quant only covers Linear/RNN)."""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def static_quant(model, backend, calib_loader):
    """Post-training static quantization (eager mode): fuse conv+relu / linear+relu, insert observers,
    run calibration images through to record activation ranges, then convert to int8."""
    m = copy.deepcopy(model).eval()
    torch.ao.quantization.fuse_modules(m, m.fuse_list, inplace=True)
    m.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(m, inplace=True)
    for x, _ in calib_loader:
        m(x)
    torch.ao.quantization.convert(m, inplace=True)
    return m


# ---------------------------------------------------------------- measurement
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, n = 0, 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return correct / n


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def size_bytes(model):
    """Bytes of the saved state_dict (works for float and quantized models alike)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


@torch.no_grad()
def latency_ms(fn, x, repeats=100, warmup=10):
    """Median latency in ms of fn(x) after warm-up."""
    for _ in range(warmup):
        fn(x)
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t)


def interleaved_latency(fns, rounds=5, b1_repeats=100, b128_repeats=20):
    """Latency of several callables measured in turns, ROUNDS times (laptop timings are noisy).
    Returns {name: dict(b1, b1_min, b1_max, b128, b128_min, b128_max)}: median of the round medians and range."""
    torch.manual_seed(SEED)
    x1, x128 = torch.randn(1, 1, 28, 28), torch.randn(128, 1, 28, 28)
    raw = {k: {"b1": [], "b128": []} for k in fns}
    for r in range(rounds):
        for k, fn in fns.items():
            raw[k]["b1"].append(latency_ms(fn, x1, b1_repeats))
            raw[k]["b128"].append(latency_ms(fn, x128, b128_repeats))
        print(f"  latency round {r + 1}/{rounds} done")
    out = {}
    for k, v in raw.items():
        out[k] = {}
        for b in ("b1", "b128"):
            out[k][b] = round(statistics.median(v[b]), 4)
            out[k][b + "_min"] = round(min(v[b]), 4)
            out[k][b + "_max"] = round(max(v[b]), 4)
    return out

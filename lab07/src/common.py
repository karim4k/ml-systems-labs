"""Shared helpers for Lab 7: data, models, training, size and latency measurement."""
import io
import os
import random
import statistics
import time
 
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
 
SEED = 42
RESULTS = os.path.join("lab07", "results")
DATA = "data"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 128
 
 
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
 
 
def get_loaders(batch=BATCH):
    """Fashion-MNIST split 55k train / 5k val / 10k test (same as Lab 3)."""
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full = datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
    g = torch.Generator().manual_seed(SEED)
    train, val = random_split(full, [55000, 5000], generator=g)
    return (DataLoader(train, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(SEED)),
            DataLoader(val, batch_size=512),
            DataLoader(test, batch_size=512))
 
 
def reseed_loader(loader, seed=SEED):
    """Reset the shuffle so every run sees the batches in the same order."""
    loader.sampler.generator.manual_seed(seed)
 
 
# ---------------------------------------------------------------- models
class BigCNN(nn.Module):
    """Oversized baseline / teacher, about 1M parameters (mostly in fc1)."""
 
    def __init__(self, c1=32, c2=64, c3=128, hidden=144):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)
 
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 14 -> 7
        x = F.relu(self.conv3(x))                    # 7 x 7
        x = torch.flatten(x, 1)
        return self.fc2(F.relu(self.fc1(x)))
 
 
class SmallCNN(nn.Module):
    """Student, about 100k parameters."""
 
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)
 
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 14 -> 7
        x = torch.flatten(x, 1)
        return self.fc2(F.relu(self.fc1(x)))
 
 
# ---------------------------------------------------------------- training
def train_epoch(model, loader, opt, masks=None, loss_fn=None):
    """One epoch. If masks is given, pruned weights are forced back to zero after every step."""
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, y, x) if loss_fn else F.cross_entropy(out, y)
        loss.backward()
        opt.step()
        if masks:
            apply_masks(model, masks)
        total += loss.item() * len(y)
        n += len(y)
    return total / n
 
 
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, n = 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return correct / n
 
 
@torch.no_grad()
def apply_masks(model, masks):
    for name, p in model.named_parameters():
        if name in masks:
            p.mul_(masks[name])
 
 
# ---------------------------------------------------------------- measurement
def prunable(model):
    """Weights (not biases) of conv and linear layers."""
    return {n: p for n, p in model.named_parameters() if n.endswith("weight")}
 
 
def count_params(model):
    return sum(p.numel() for p in model.parameters())
 
 
def count_nonzero(model):
    return sum(int((p != 0).sum()) for p in model.parameters())
 
 
def dense_size_bytes(model):
    """Size of the saved state_dict (dense float32), measured by saving to memory."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes
 
 
def count_macs(model):
    """Multiply-accumulates for one 1x28x28 image, counted with forward hooks.
    Also returns 'effective' MACs that skip zero weights (what an ideal sparse kernel would do)."""
    stats = {"macs": 0, "nz_macs": 0}
 
    def hook(m, inp, out):
        w = m.weight
        if isinstance(m, nn.Conv2d):
            per_out = out.shape[2] * out.shape[3]           # output positions per channel
            stats["macs"] += w.numel() * per_out
            stats["nz_macs"] += int((w != 0).sum()) * per_out
        else:
            stats["macs"] += w.numel()
            stats["nz_macs"] += int((w != 0).sum())
 
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28, device=next(model.parameters()).device))
    for h in hs:
        h.remove()
    return stats["macs"], stats["nz_macs"]
 
 
@torch.no_grad()
def latency_ms(model, batch=1, repeats=100, threads=None):
    """Median CPU latency in ms after warm-up. Same random input every time."""
    if threads:
        torch.set_num_threads(threads)
    model = model.to("cpu").eval()
    x = torch.randn(batch, 1, 28, 28)
    for _ in range(10):
        model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)
 
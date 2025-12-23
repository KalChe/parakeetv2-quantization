# speed and memory of one clip on GPU and CPU
import time

import matplotlib.pyplot as plt
import psutil
import torch

from utils import load_model


def bench(device):
    model = load_model(device).to(device)
    model.transcribe(["tts.wav"])  # warm up
    start = time.time()
    model.transcribe(["tts.wav"])
    ms = (time.time() - start) * 1000
    used = torch.cuda.max_memory_allocated() if device == "cuda" else psutil.Process().memory_info().rss
    return ms, used / 1e6


gpu, cpu = bench("cuda"), bench("cpu")
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, title, unit, values in zip(axes, ("speed", "memory"), ("ms", "mb"), zip(gpu, cpu)):
    ax.bar(["GPU", "CPU"], values, color=["green", "blue"])
    ax.set(title=title, ylabel=unit)
fig.tight_layout()
fig.savefig("figures/benchmark_results.png")

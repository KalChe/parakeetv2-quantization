# makes transcripts.js for the demo page, needs LJSpeech and a CUDA GPU
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from utils import load_model, load_samples, wer

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(device)
samples = load_samples(100)
files = [str(ROOT / "tts.wav")] + [path for path, _ in samples]

layers = [m for m in model.encoder.modules() if isinstance(m, torch.nn.Linear)]
originals = [layer.weight.data.clone() for layer in layers]


def quantize(w, bits, scale):
    top = 2 ** (bits - 1) - 1
    largest = w.abs().max() if scale == "layer" else w.abs().amax(dim=1, keepdim=True)
    step = largest.clamp(min=1e-12) / top
    return (w / step).round().clamp(-top, top) * step


def transcribe():
    out = model.transcribe(files, batch_size=16, verbose=False)
    out = out[0] if isinstance(out, tuple) else out
    texts = [getattr(o, "text", o) for o in out]
    error = np.mean([wer(ref, hyp) for (_, ref), hyp in zip(samples, texts[1:])]) * 100
    return {"clips": texts[:2], "wer": round(float(error), 1)}


results = {"original": transcribe()}
for scale in ("layer", "row"):
    for bits in range(8, 1, -1):
        for layer, w in zip(layers, originals):
            layer.weight.data.copy_(quantize(w, bits, scale))
        results[f"{scale}-{bits}"] = transcribe()
        print(scale, bits, results[f"{scale}-{bits}"], flush=True)

rounded = sum(w.numel() for w in originals)
total = sum(p.numel() for p in model.parameters())
text = "// Made by transcribe.py\nconst ROUNDED_WEIGHTS = %d, ALL_WEIGHTS = %d;\nconst TRANSCRIPTS = %s;\n"
(ROOT / "docs" / "transcripts.js").write_text(text % (rounded, total, json.dumps(results, indent=1)), encoding="utf-8")

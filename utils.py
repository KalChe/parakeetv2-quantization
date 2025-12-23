import signal
import time
from pathlib import Path

from config import LJSPEECH, MODEL

if not hasattr(signal, "SIGKILL"):  # NeMo expects this on Windows
    signal.SIGKILL = signal.SIGTERM


def load_model(device="cpu"):
    import nemo.collections.asr as nemo_asr
    return nemo_asr.models.ASRModel.from_pretrained(MODEL, map_location=device).eval().to(device)


def load_samples(count):
    root = Path(LJSPEECH)
    lines = (root / "metadata.csv").read_text(encoding="utf-8").splitlines()[:count]
    rows = [line.split("|") for line in lines]
    return [(str(root / "wavs" / f"{row[0]}.wav"), row[2]) for row in rows]


def text_of(out):
    while isinstance(out, (list, tuple)):
        out = out[0]
    return getattr(out, "text", out)


def error_rate(ref, hyp):
    # edit distance over reference length
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        last, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (r != h))
    return row[-1] / len(ref)


def wer(ref, hyp):
    return error_rate(ref.lower().split(), hyp.lower().split())


def cer(ref, hyp):
    return error_rate(ref.lower().replace(" ", ""), hyp.lower().replace(" ", ""))


def evaluate(transcribe, samples):
    start = time.time()
    texts = [transcribe(path) for path, _ in samples]
    seconds = (time.time() - start) / len(samples)
    refs = [ref for _, ref in samples]
    return {
        "wer": 100 * sum(map(wer, refs, texts)) / len(texts),
        "cer": 100 * sum(map(cer, refs, texts)) / len(texts),
        "seconds": seconds,
    }

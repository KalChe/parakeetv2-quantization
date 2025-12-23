import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from torch import nn

import config
from utils import evaluate, load_model, load_samples, text_of

METHODS = {
    "baseline": ["fp32"],
    "ptq": ["ptq"],
    "smoothquant": ["smoothquant"],
    "openvino": ["performance", "mixed"],
}


def size_mb(model):
    packed = [m.weight() for m in model.modules() if callable(getattr(m, "weight", None))]
    tensors = [*model.parameters(), *model.buffers(), *packed]
    return sum(t.numel() * t.element_size() for t in tensors) / 2**20


def dynamic_int8(model):
    model.encoder = torch.quantization.quantize_dynamic(model.encoder, {nn.Linear}, dtype=torch.qint8)


def norms_and_layers(encoder):
    # each LayerNorm and the linear layers that read its output
    for block in encoder.layers:
        att = block.self_attn
        yield block.norm_feed_forward1, [block.feed_forward1.linear1]
        yield block.norm_self_att, [att.linear_q, att.linear_k, att.linear_v]
        yield block.norm_feed_forward2, [block.feed_forward2.linear1]


def largest_activations(model, norms, samples):
    # run real speech and keep the largest value seen in each channel
    largest = {}

    def record(norm, _, out):
        peak = out.abs().amax((0, 1))
        largest[norm] = torch.maximum(largest.get(norm, peak), peak)

    hooks = [norm.register_forward_hook(record) for norm in norms]
    for path, _ in samples:
        model.transcribe([path], verbose=False)
    for hook in hooks:
        hook.remove()
    return largest


def smooth(model, samples, alpha=config.SMOOTHQUANT_ALPHA):
    # move large activations into the weights through each LayerNorm
    pairs = list(norms_and_layers(model.encoder))
    largest = largest_activations(model, [norm for norm, _ in pairs], samples)
    for norm, layers in pairs:
        act = largest[norm].clamp(min=1e-5)
        weight = torch.stack([m.weight.abs().amax(0) for m in layers]).amax(0).clamp(min=1e-5)
        s = act.pow(alpha) / weight.pow(1 - alpha)
        norm.weight.data /= s
        norm.bias.data /= s
        for m in layers:
            m.weight.data *= s
    print("smoothed", len(pairs), "layers")


def features(model, path):
    audio = torch.from_numpy(sf.read(path)[0]).float()[None]
    return model.preprocessor(input_signal=audio, length=torch.tensor([audio.shape[1]]))


def openvino_int8(model, samples, preset):
    # quantize the encoder with NNCF, keep the decoder in PyTorch
    import nncf
    import openvino as ov
    from nncf.quantization.advanced_parameters import AdvancedQuantizationParameters, AdvancedSmoothQuantParameters

    clips = [features(model, path) for path, _ in samples]

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = model.encoder

        def forward(self, audio_signal, length):
            return self.encoder(audio_signal=audio_signal, length=length)

    encoder = nncf.quantize(
        Encoder().eval(),
        nncf.Dataset(clips, lambda c: {"audio_signal": c[0], "length": c[1]}),
        model_type=nncf.ModelType.TRANSFORMER,
        preset=nncf.QuantizationPreset[preset],
        subset_size=len(clips),
        fast_bias_correction=True,
        advanced_parameters=AdvancedQuantizationParameters(
            smooth_quant_alphas=AdvancedSmoothQuantParameters(matmul=-1, convolution=-1)),
    )
    traced = torch.jit.trace(encoder, clips[0], strict=False, check_trace=False)
    path = Path(config.OUTPUT_DIR) / f"parakeet_int8_{preset.lower()}.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov.convert_model(traced), path, compress_to_fp16=False)
    compiled = ov.Core().compile_model(path, "CPU", {
        "PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": config.OPENVINO_NUM_THREADS})

    def transcribe(wav):
        signal, length = features(model, wav)
        out = torch.from_numpy(compiled({"audio_signal": signal.numpy(), "length": length.numpy()})[0])
        factor = model.encoder.subsampling_factor
        return text_of(model.decoding.rnnt_decoder_predictions_tensor(
            encoder_output=out, encoded_lengths=(length + factor - 1) // factor, return_hypotheses=False))

    return transcribe, (path.stat().st_size + path.with_suffix(".bin").stat().st_size) / 2**20


@torch.no_grad()
def run(name):
    samples = load_samples(config.TEST_SAMPLES)
    model = load_model()
    if name == "smoothquant":
        # calibrate on clips that are not in the test
        clips = load_samples(config.TEST_SAMPLES + config.CALIBRATION_SAMPLES)
        smooth(model, clips[config.TEST_SAMPLES:])
    if name in ("ptq", "smoothquant"):
        dynamic_int8(model)
    if name in ("performance", "mixed"):
        transcribe, size = openvino_int8(model, samples[:config.CALIBRATION_SAMPLES], name.upper())
    else:
        transcribe, size = lambda wav: text_of(model.transcribe([wav], verbose=False)), size_mb(model)
    result = {"size_mb": size, **evaluate(transcribe, samples)}
    out = Path(config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))


def compare():
    print(f"{'model':<12} {'size MB':>8} {'WER %':>7} {'CER %':>7} {'s/clip':>7}")
    for path in sorted(Path(config.RESULTS_DIR).glob("*.json")):
        r = json.loads(path.read_text())
        print(f"{path.stem:<12} {r['size_mb']:>8.0f} {r['wer']:>7.2f} {r['cer']:>7.2f} {r['seconds']:>7.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=[*METHODS, "compare", "all"])
    method = parser.parse_args().method
    for name in sum(METHODS.values(), []) if method == "all" else METHODS.get(method, []):
        run(name)
    compare()

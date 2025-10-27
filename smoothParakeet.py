# windows signal compatibility
import signal
if not hasattr(signal, 'SIGKILL'):
    signal.SIGKILL = signal.SIGTERM

import torch
import torch.nn as nn
import torch.quantization
import nemo.collections.asr as nemo_asr
import time
import psutil
import matplotlib.pyplot as plt
import os
import gc
from tqdm import tqdm
import numpy as np
from functools import partial

@torch.no_grad()
def quantize_weight_per_channel_absmax(w, n_bits=8):
    # w: (out_features, in_features) - quantize weights only, store as float
    scales = w.abs().max(dim=-1, keepdim=True)[0]
    q_max = 2 ** (n_bits - 1) - 1
    scales.clamp_(min=1e-5).div_(q_max)
    w.div_(scales).round_().mul_(scales)
    return w

@torch.no_grad()
def quantize_model_weights(model, n_bits=8):
    # quantize only weights, no activation quantization (to avoid overhead)
    quantized_count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            quantize_weight_per_channel_absmax(module.weight.data, n_bits=n_bits)
            quantized_count += 1
    return quantized_count

@torch.no_grad()
def get_act_scales(model, audio_files):
    # collect activation statistics using forward hooks
    model.eval()
    act_scales = {}
    
    def stat_tensor(name, tensor):
        if tensor.dim() < 2:
            return
        hidden_dim = tensor.shape[-1]
        tensor = tensor.view(-1, hidden_dim).abs().detach()
        current_max = torch.max(tensor, dim=0)[0].float().cpu()
        act_scales[name] = torch.max(act_scales.get(name, current_max), current_max)
    
    def stat_hook(m, x, y, name):
        if isinstance(x, tuple):
            x = x[0]
        stat_tensor(name, x)
    
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lambda m, x, y, n=name: stat_hook(m, x, y, n)))
    
    # disable cuda graphs for hook compatibility
    orig_strategy, orig_labels = None, None
    if hasattr(model, 'cfg') and hasattr(model.cfg, 'decoding'):
        orig_strategy = model.cfg.decoding.get('strategy', None)
        model.cfg.decoding.strategy = 'greedy'
        # only set loop_labels if it exists in config
        if 'loop_labels' in model.cfg.decoding:
            orig_labels = model.cfg.decoding.get('loop_labels', None)
            model.cfg.decoding.loop_labels = False
        if hasattr(model, 'change_decoding_strategy'):
            model.change_decoding_strategy(model.cfg.decoding)
    
    try:
        for audio in tqdm(audio_files, desc="calibrating"):
            _ = model.transcribe([audio], batch_size=1)
    finally:
        if hasattr(model, 'cfg') and hasattr(model.cfg, 'decoding'):
            if orig_strategy:
                model.cfg.decoding.strategy = orig_strategy
            if orig_labels and 'loop_labels' in model.cfg.decoding:
                model.cfg.decoding.loop_labels = orig_labels
        for h in hooks:
            h.remove()
    return act_scales

def find_ln_linear_pairs(model, act_scales):
    # find layernorm->linear pairs via parent-child traversal
    pairs = []
    name_to_module = dict(model.named_modules())
    
    for ln_name, ln_module in model.named_modules():
        if not isinstance(ln_module, nn.LayerNorm):
            continue
        
        # search for next linear in module tree
        ln_parts = ln_name.split('.')
        for fc_name, fc_module in model.named_modules():
            if not isinstance(fc_module, nn.Linear):
                continue
            if fc_name not in act_scales:
                continue
            
            # check if linear comes after layernorm in same branch
            fc_parts = fc_name.split('.')
            if len(fc_parts) > len(ln_parts):
                # check if linear is under same parent path
                if fc_parts[:len(ln_parts)] == ln_parts or fc_parts[:len(ln_parts)-1] == ln_parts[:-1]:
                    pairs.append((ln_name, fc_name, ln_module, fc_module))
                    break
    
    return pairs

@torch.no_grad()
def smooth_ln_fcs(ln, fcs, act_scales, alpha=0.5):
    # apply smoothquant: scale = (act^alpha) / (weight^(1-alpha))
    if not isinstance(fcs, list):
        fcs = [fcs]
    
    device, dtype = fcs[0].weight.device, fcs[0].weight.dtype
    act_scales = act_scales.to(device=device, dtype=dtype)
    
    weight_scales = torch.cat([fc.weight.abs().max(dim=0, keepdim=True)[0] for fc in fcs], dim=0)
    weight_scales = weight_scales.max(dim=0)[0].clamp(min=1e-5)
    scales = (act_scales.pow(alpha) / weight_scales.pow(1 - alpha)).clamp(min=1e-5, max=1e3)
    
    if hasattr(ln, 'weight') and ln.weight is not None:
        ln.weight.div_(scales)
    if hasattr(ln, 'bias') and ln.bias is not None:
        ln.bias.div_(scales)
    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))

@torch.no_grad()
def apply_smoothquant(model, act_scales, alpha=0.5):
    # apply smoothquant to all ln->linear pairs
    pairs = find_ln_linear_pairs(model, act_scales)
    print(f"applying smoothquant to {len(pairs)} pairs")
    for ln_name, linear_name, ln_module, linear_module in pairs:
        if linear_name in act_scales:
            smooth_ln_fcs(ln_module, [linear_module], act_scales[linear_name], alpha)

def quantize_model(model, n_bits=8):
    # quantize only weights of all linear layers
    quantized_count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            quantize_weight_per_channel_absmax(module.weight.data, n_bits=n_bits)
            quantized_count += 1
    return quantized_count

def quantize_gpu(model):
    # quantize model weights for gpu inference (weight-only int8)
    count = quantize_model(model, n_bits=8)
    print(f"quantized {count} linear layers to int8 (weight-only)")
    return model

def quantize_cpu(model):
    # quantize model weights for cpu inference (weight-only int8)
    model.cpu()
    count = quantize_model(model, n_bits=8)
    print(f"quantized {count} linear layers to int8 (weight-only)")
    return model

def benchmark_gpu(model, audio_file):
    # simple gpu benchmark like benchmark.py
    model.eval()
    
    # warmup
    temp = model.transcribe([audio_file])
    torch.cuda.reset_peak_memory_stats()
    
    # benchmark
    start = time.time()
    result = model.transcribe([audio_file])
    gpu_time = (time.time() - start) * 1000
    gpu_memory = torch.cuda.max_memory_allocated() / 1e6
    
    return gpu_time, gpu_memory, result[0]

def benchmark_cpu(model, audio_file):
    # simple cpu benchmark like benchmark.py
    model.eval()
    model.cpu()
    
    # warmup
    temp = model.transcribe([audio_file])
    
    # benchmark
    start = time.time()
    result = model.transcribe([audio_file])
    cpu_time = (time.time() - start) * 1000
    cpu_memory = psutil.Process().memory_info().rss / 1e6
    
    return cpu_time, cpu_memory, result[0]

def main():
    device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_cpu = torch.device("cpu")
    audio_file = 'tts.wav'
    
    print(device_gpu)
    print(device_cpu)
    
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    
    results = {}
    
    # base model gpu
    model_base_gpu = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2").eval().to(device_gpu)
    gpu_time, gpu_mem, gpu_text = benchmark_gpu(model_base_gpu, audio_file)
    results['base_gpu'] = {'time': gpu_time, 'memory': gpu_mem, 'text': gpu_text}
    print(f"time: {gpu_time:.2f} ms, memory: {gpu_mem:.2f} mb")
    del model_base_gpu
    torch.cuda.empty_cache()
    gc.collect()

    # base model cpu
    model_base_cpu = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2").eval().to(device_cpu)
    cpu_time, cpu_mem, cpu_text = benchmark_cpu(model_base_cpu, audio_file)
    results['base_cpu'] = {'time': cpu_time, 'memory': cpu_mem, 'text': cpu_text}
    print(f"time: {cpu_time:.2f} ms, memory: {cpu_mem:.2f} mb")
    del model_base_cpu
    gc.collect()
    
    # smoothquant gpu (quantized)
    model_sq_gpu = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2").eval().to(device_gpu)
    torch.save(model_sq_gpu.state_dict(), 'checkpoints/backup_sq_gpu.pt')
    act_scales = get_act_scales(model_sq_gpu, [audio_file])
    apply_smoothquant(model_sq_gpu, act_scales, alpha=0.5)
    model_sq_gpu = quantize_gpu(model_sq_gpu)
    torch.save(model_sq_gpu.state_dict(), 'checkpoints/smoothquant_gpu_quantized.pt')
    sq_gpu_time, sq_gpu_mem, sq_gpu_text = benchmark_gpu(model_sq_gpu, audio_file)
    results['sq_gpu'] = {'time': sq_gpu_time, 'memory': sq_gpu_mem, 'text': sq_gpu_text}
    print(f"time: {sq_gpu_time:.2f} ms, memory: {sq_gpu_mem:.2f} mb")
    del model_sq_gpu
    torch.cuda.empty_cache()
    gc.collect()
    
    # smoothquant + cpu quantization
    model_sq_cpu = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2").eval().to(device_cpu)
    apply_smoothquant(model_sq_cpu, act_scales, alpha=0.5)
    model_sq_cpu_q = quantize_cpu(model_sq_cpu)
    torch.save(model_sq_cpu_q.state_dict(), 'checkpoints/smoothquant_cpu_quantized.pt')
    sq_cpu_time, sq_cpu_mem, sq_cpu_text = benchmark_cpu(model_sq_cpu_q, audio_file)
    results['sq_cpu_quant'] = {'time': sq_cpu_time, 'memory': sq_cpu_mem, 'text': sq_cpu_text}
    print(f"time: {sq_cpu_time:.2f} ms, memory: {sq_cpu_mem:.2f} mb")
    del model_sq_cpu, model_sq_cpu_q
    gc.collect()
    
    # generate plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    labels = ['Base GPU', 'Base CPU', 'SQ GPU', 'SQ CPU Quant']
    times = [results['base_gpu']['time'], results['base_cpu']['time'], 
             results['sq_gpu']['time'], results['sq_cpu_quant']['time']]
    memories = [results['base_gpu']['memory'], results['base_cpu']['memory'],
                results['sq_gpu']['memory'], results['sq_cpu_quant']['memory']]
    colors = ['green', 'blue', 'orange', 'red']
    
    ax1.bar(labels, times, color=colors)
    ax1.set_ylabel('ms')
    ax1.set_title('inference latency')
    ax1.tick_params(axis='x', rotation=15)
    
    ax2.bar(labels, memories, color=colors)
    ax2.set_ylabel('mb')
    ax2.set_title('memory usage')
    ax2.tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    plt.savefig('figures/smoothquant_benchmark.png', dpi=150)
    print("saved to figures/smoothquant_benchmark.png")
    
    # print summary
    print(f"{'Model':<20} {'Time (ms)':<12} {'Memory (MB)':<12}")
    print("-" * 44)
    for name, data in results.items():
        print(f"{name:<20} {data['time']:<12.2f} {data['memory']:<12.2f}")

if __name__ == "__main__":
    main()

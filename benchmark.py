# a windows compatible signal handling - comment out if this isn't an issue on your machine
import signal
if not hasattr(signal, 'SIGKILL'):
    signal.SIGKILL = signal.SIGTERM  # sigterm windows fallback - closest thing to sigkill

import torch   # torch is required before nemo
import nemo.collections.asr as nemo_asr  #  imports the actual nemo package for parakeet asr capabilities
### from datasets import load_dataset
import time
import psutil # for cpu memory logging
import matplotlib.pyplot as plt
import os

import requests

#text speech url and path

'''
url = ""
audio_path = ""  # downloaded audio file path

with open(audio_path, "wb") as f:
    f.write(requests.get(url).content)

print(audio_path)
'''

audio_file = 'tts.wav'

def main():
    device1 = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # SHOULD be using cuda if done correctly
    device2 = torch.device('cpu')
    print(device1) # checks if cuda was properly assigned or the import failed

    asr_model1 = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")
    asr_model2 = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")

    asr_model1.eval().to(device1)  # model on cuda device
    asr_model2.eval().to(device2)  # model on cpu device

    #dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation", trust_remote_code=True)
    # avoid torchcodec audio decoding - use the array directly
    #audio_file = dataset[0]["file"]
    
    # warmup runs to avoid cold start - to prevent excessively misleading times
    warmupGPU = asr_model1.transcribe([audio_file])
    torch.cuda.reset_peak_memory_stats()  # reset memory tracking after warmup
    
    # 4060 bench
    start = time.time()
    result = asr_model1.transcribe([audio_file])
    gpu_time = (time.time() - start) * 1000
    gpu_memory = torch.cuda.max_memory_allocated() / 1e6
    print(gpu_time)
    print(gpu_memory)
    print(result[0])

    # cpu warmup
    warmupCPU = asr_model2.transcribe([audio_file])

    ### For reference GPU did 6.33 SECONDS / it before warm, and after 7.14 it / seconds
    ### For reference CPU did 2.25 SECONDS / it before warm, and after 1.95 SECONDS / it
    ### Warmup helps a lot with consistency and fairness to ensure we don't include time where GPU isn't running
    
    #cpu bench
    start = time.time()
    result = asr_model2.transcribe([audio_file])
    cpu_time = (time.time() - start) * 1000
    cpu_memory = psutil.Process().memory_info().rss / 1e6
    print(cpu_time)
    print(cpu_memory)
    print(result[0])

    #graphs
    os.makedirs("figures", exist_ok=True)
    
    devices = ['GPU', 'CPU'] # 4060 GPU, i7 CPU
    times = [gpu_time, cpu_time]
    memories = [gpu_memory, cpu_memory]
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.bar(devices, times, color=['green', 'blue'])
    plt.ylabel('ms')
    plt.title('speed')
    
    plt.subplot(1, 2, 2)
    plt.bar(devices, memories, color=['green', 'blue'])
    plt.ylabel('mb')
    plt.title('memory')
    
    plt.tight_layout()
    plt.savefig('figures/benchmark_results.png')

if __name__ == "__main__":
    main()
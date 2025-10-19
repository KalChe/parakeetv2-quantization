# Parakeet Quantization

Quantization experiments with NVIDIA's Parakeet-TDT 0.6B v2 ASR model.

Slideshow [link](https://docs.google.com/presentation/d/1onliJd8v1fkG2g15TDsH3s0hbPHDpxmTi69_HJM5h1w/edit?usp=sharing)

## Requirements

- Python 3.11 (required for NeMo compatibility)
- CUDA 12.9 compatible GPU   (works with other vers but this is the setup I had)

## Setup

1. Clone the repository:
```bash
git clone https://github.com/KalChe/parakeetv2-quantization.git
cd parakeetv2-quantization
```

2. Create a virtual environment with Python 3.11:
```bash
python -m venv venv
```

3. Activate the virtual environment:
```bash
.\venv\Scripts\Activate.ps1
```

4. Install PyTorch with CUDA support (check what version of nvcc you have for this):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu129
```

5. Install other dependencies:
```bash
pip install -r requirements.txt
```

## Running

Make sure you're using the virtual environment Python:

```bash
.\venv\Scripts\python.exe benchmark.py
```

Or activate the venv first:
```bash
.\venv\Scripts\Activate.ps1
python benchmark.py
```

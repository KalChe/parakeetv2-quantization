# Parakeet ASR INT8 Quantization

This repository implements **INT8 quantization** for the NVIDIA Parakeet ASR model using OpenVINO and NNCF.

## Quick Start

```powershell
# Activate environment
.\venv\Scripts\Activate.ps1

# Run OpenVINO INT8 quantization (recommended)
python main.py openvino

# Or run individual methods
python main.py baseline      # FP32 baseline
python main.py ptq           # PyTorch PTQ
python main.py smoothquant   # SmoothQuant
python main.py compare       # Compare all results
python main.py all           # Run everything
```

## Configuration

All settings are centralized in `config.py`. Override via environment variables:

## Requirements

- Python 3.11+
- PyTorch 2.x with CUDA
- NeMo Toolkit 2.0
- OpenVINO 2024+
- NNCF

See `requirements.txt` for full dependencies.

## Dataset

This project uses LJSpeech-1.1 for evaluation. Download from:
https://keithito.com/LJ-Speech-Dataset/

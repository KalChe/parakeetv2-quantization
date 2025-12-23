import os

MODEL = "nvidia/parakeet-tdt-0.6b-v2"
LJSPEECH = os.getenv("LJSPEECH_PATH", "LJSpeech-1.1/LJSpeech-1.1")
TEST_SAMPLES = int(os.getenv("TEST_SAMPLES", "100"))
CALIBRATION_SAMPLES = int(os.getenv("CALIBRATION_SAMPLES", "300"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
RESULTS_DIR = os.getenv("RESULTS_DIR", "evaluation_results")
SMOOTHQUANT_ALPHA = float(os.getenv("SMOOTHQUANT_ALPHA", "0.5"))
OPENVINO_NUM_THREADS = int(os.getenv("OPENVINO_NUM_THREADS", "4"))

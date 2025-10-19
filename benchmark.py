# a windows compatible signal handling - comment out if this isn't an issue on your machine
import signal
if not hasattr(signal, 'SIGKILL'):
    signal.SIGKILL = signal.SIGTERM  # sigterm windows fallback - closest thing to sigkill

import torch   # torch is required before nemo
import nemo.collections.asr as nemo_asr  #  imports the actual nemo package for parakeet asr capabilities

def main():
    device1 = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # SHOULD be using cuda if done correctly
    device2 = torch.device('cpu')
    print(device1) # checks if cuda was properly assigned or the import failed

    asr_model1 = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")
    asr_model2 = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")

    asr_model1.eval().to(device1)  # model on cuda device
    asr_model2.eval().to(device2)  # model on cpu device


if __name__ == "__main__":
    main()

import nemo.collections.asr as nemo_asr
import torch as t
import tensorflow as tf
import numpy as np


asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")


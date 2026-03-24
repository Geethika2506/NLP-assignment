import math
import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

for filename in [
    "00_setup.py",
    "01_batching.py",
    "02_core_modules.py",
    "03_models_bert_bart.py",
    "04_model_gpt_skeleton.py",
    "05_training_utils_and_demos.py",
]:
    with open(filename, "r", encoding="utf-8") as f:
        exec(compile(f.read(), filename, "exec"), globals())

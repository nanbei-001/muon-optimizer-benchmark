import random

import numpy as np
import torch


def seed_everything(seed, cpu_threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False


def generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)

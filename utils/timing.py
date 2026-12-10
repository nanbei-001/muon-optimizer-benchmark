from time import perf_counter

import torch


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(device, operation, repeats, warmup=3):
    for _ in range(warmup):
        operation()
    synchronize(device)
    start = perf_counter()
    for _ in range(repeats):
        operation()
    synchronize(device)
    return (perf_counter() - start) / repeats

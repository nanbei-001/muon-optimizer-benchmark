import math

import torch
from scipy.optimize import brentq

MINIMIZER = brentq(lambda x: x - 2 * math.sin(x), 1, 2)


def nonconvex(weight):
    value = (0.5 * weight.square() + 2 * weight.cos()).sum()
    return value, (weight - 2 * weight.sin(),), (weight.abs() - MINIMIZER).norm()


def optimum(size):
    return size * (0.5 * MINIMIZER ** 2 + 2 * math.cos(MINIMIZER))

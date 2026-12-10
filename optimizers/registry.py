import torch

from .adamuon import AdaMuon
from .muon import Muon
from .muon2 import Muon2
from .namo import NAMO
from .normuon import NorMuon

MATRIX_OPTIMIZERS = dict(muon=Muon, normuon=NorMuon, adamuon=AdaMuon, namo=NAMO, muon2=Muon2)
TRAIN_OPTIMIZERS = ("adamw", *MATRIX_OPTIMIZERS)
MATH_OPTIMIZERS = ("sgd", "adamw", "muon-svd", "muon-ns", "normuon", "adamuon", "namo", "muon2")


def build_optimizer(name, params, lr, weight_decay=0.0, **settings):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    if name in {"muon-svd", "muon-ns"}:
        settings = dict(settings, method="svd" if name == "muon-svd" else "quintic")
        name = "muon"
    return MATRIX_OPTIMIZERS[name](params, lr=lr, weight_decay=weight_decay, **settings)


def model_optimizers(model, name, lr, adam_lr, weight_decay, **settings):
    hidden, auxiliary = [], []
    for key, parameter in model.named_parameters():
        destination = hidden if key.startswith("blocks.") and parameter.ndim == 2 else auxiliary
        destination.append(parameter)
    if name == "adamw":
        return [build_optimizer(name, [{"params": hidden}, {"params": auxiliary, "lr": adam_lr}],
                                lr, weight_decay)]
    return [
        build_optimizer(name, hidden, lr, weight_decay, **settings),
        build_optimizer("adamw", auxiliary, adam_lr, weight_decay),
    ]

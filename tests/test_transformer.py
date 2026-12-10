import torch

from experiments.exp04_transformer import train
from models.gpt import GPT
from optimizers.registry import model_optimizers


def test_causal_and_grouped():
    model = GPT(12, 1, 2, 8, 4)
    original = torch.tensor([[1, 2, 3, 4]])
    perturbed = torch.tensor([[1, 2, 8, 9]])
    torch.testing.assert_close(model(original)[0][:, :2], model(perturbed)[0][:, :2])
    assert model.output.weight is model.token_embedding.weight
    for name in ("adamw", "muon"):
        optimizers = model_optimizers(model, name, 0.01, 0.001, 0)
        params = [parameter for optimizer in optimizers for group in optimizer.param_groups for parameter in group["params"]]
        assert len(params) == len(set(params)) == len(list(model.parameters()))


def test_checkpoint_resume(tmp_path):
    cfg = dict(n_layer=1, n_head=2, n_embd=8, block_size=4, batch_size=2, accumulation=1,
               eval_interval=1, eval_batches=2, warmup=1, adamw_lr=0.001,
               precision="fp32", weight_decay=0.1, checkpoint_interval=1)
    spec = dict(seed=42, steps=3, algorithm="namo", phase="final", lr=0.002)
    data = ({key: torch.arange(60) % 12 for key in ("train", "tune", "validation")}, 12)
    device = torch.device("cpu")
    full, partial, resumed = (tmp_path / folder for folder in ("full", "partial", "resumed"))
    for folder in (full, partial, resumed):
        folder.mkdir()
    clean_rows = []
    train(device, cfg, data, spec, "paper", 1, clean_rows.append, full, None)

    def stop(row):
        if row["step"] == 2:
            raise InterruptedError

    try:
        train(device, cfg, data, spec, "paper", 1, stop, partial, None)
    except InterruptedError:
        pass
    else:
        raise AssertionError("Training was expected to be interrupted")
    rows = []
    train(device, cfg, data, spec, "paper", 1, rows.append, resumed, partial)
    for key in ("train_loss", "val_loss", "gradient_norm", "learning_rate", "tokens_seen"):
        assert [row[key] for row in rows] == [row[key] for row in clean_rows]

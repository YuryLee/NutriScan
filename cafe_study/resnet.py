"""Train only the Café 1 baseline with target scaling fitted on the training IDs."""

import sys

import torch

from cohort import BASE

sys.path.insert(0, str(BASE / "scripts"))
from train_baseline import make_model, normalize, targets_for, TARGETS

device = torch.device("cuda")
epochs, batch = 15, 32


@torch.inference_mode()
def predict(model, x, center, scale):
    model.eval()
    return (
        torch.cat([model(normalize(m)) for m in x.split(batch)]).cpu().numpy() * scale
        + center
    )


__all__ = [
    "make_model",
    "normalize",
    "targets_for",
    "TARGETS",
    "batch",
    "epochs",
    "predict",
]

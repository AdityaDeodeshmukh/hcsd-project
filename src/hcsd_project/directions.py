"""Attribute directions in W space, fitted from CLIP attribute scores.

For each attribute: d = mean(w of the top `frac`) - mean(w of the bottom `frac`),
normalized to a unit vector d_hat. sigma = std(w @ d_hat) is the natural spread
of the faces along d_hat, so an edit of alpha = 1 moves a face by one typical step.
"""

import json
from pathlib import Path

import numpy as np
import torch


def mean_diff_direction(w, scores, frac=0.1):
    """Unit direction from the lowest to the highest `frac` of `scores`. Returns (d_hat [D], sigma)."""
    w = np.asarray(w, dtype=np.float64)
    scores = np.asarray(scores)

    if len(w) != len(scores):
        raise ValueError(f"w has {len(w)} rows but scores has {len(scores)}")

    k = max(1, int(round(frac * len(scores))))
    order = np.argsort(scores)
    d = w[order[-k:]].mean(axis=0) - w[order[:k]].mean(axis=0)
    d_hat = d / np.linalg.norm(d)
    sigma = float((w @ d_hat).std())

    return d_hat.astype(np.float32), sigma


def fit_directions(out_dir, frac=0.1):
    """One direction per prompt pair, from w.npy and attribute_scores.json in `out_dir`."""
    out_dir = Path(out_dir)
    w = np.load(out_dir / "w.npy")
    data = json.loads((out_dir / "attribute_scores.json").read_text())
    pairs = [p for p in data["prompts"] if len(p) >= 2 and p[0] in data["scores"]]

    directions, sigmas, corrs = [], [], []
    for p in pairs:
        s = np.asarray(data["scores"][p[0]])
        d_hat, sigma = mean_diff_direction(w, s, frac)
        directions.append(d_hat)
        sigmas.append(sigma)
        corrs.append(np.corrcoef(w @ d_hat, s)[0, 1])   # how well the direction explains the score

    return {
        "directions": np.stack(directions),              # [P, D], unit vectors
        "sigma": np.array(sigmas, dtype=np.float32),     # [P]
        "corr": np.array(corrs, dtype=np.float32),       # [P]
        "targets": np.array([p[0] for p in pairs]),
        "neutrals": np.array([p[1] for p in pairs]),
        "frac": np.float32(frac),
        "n_latents": np.int64(len(w)),
        "score": np.array(data.get("score", "cos_diff")),
    }


def save_directions(result, path):
    np.savez(path, **result)


def load_directions(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def edit_wplus(w, direction, sigma, alpha, layers, num_ws):
    """Move w along `direction` by alpha * sigma, on the half-open layer range `layers` only.

    w: [n, D] numpy array or tensor. Returns W+ of shape [n, num_ws, D], float32.
    The other layers keep the original w, so the edit can be limited to coarse,
    middle or fine layers.
    """
    w = torch.as_tensor(w, dtype=torch.float32)
    step = alpha * float(sigma) * torch.as_tensor(direction, dtype=torch.float32, device=w.device)
    wplus = w[:, None, :].repeat(1, num_ws, 1)
    start, stop = layers
    wplus[:, start:stop] += step

    return wplus
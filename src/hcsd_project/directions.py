"""Attribute directions in W space, fitted from CLIP attribute scores.

For each attribute: d = mean(w of the top `frac`) - mean(w of the bottom `frac`),
normalized to a unit vector d_hat. sigma = std(w @ d_hat) is the natural spread
of the faces along d_hat, so an edit of alpha = 1 moves a face by one typical step.

The top and bottom groups also differ in attributes we do not want to edit
(in FFHQ mostly gender and age), so d_hat picks those up too. Passing
`confound_scores` fits a direction for each confound the same way and removes
those components from every attribute direction (conditional manipulation,
as in InterFaceGAN).

method="ridge" uses the normal of a ridge regression of the score on w instead of
the mean difference. The mean difference of a top group also contains whatever
co-occurs with the attribute, and removing a confound from it can then push the
edit the other way (for example bangs turning into ageing). The regression normal
holds the other directions fixed, which is what the confound removal assumes.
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


def ridge_direction(w, scores, ridge=0.01):
    """Unit normal of a ridge regression of the z-scored `scores` on w. Returns (d_hat [D], sigma).

    The regression weight says how the score changes when w moves along one
    direction with the others held fixed. Attributes that only co-occur with this
    one (in FFHQ: gender and age) are therefore not folded in, unlike the mean
    difference. `ridge` is relative to the mean variance of w.
    """
    w = np.asarray(w, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)

    if len(w) != len(scores):
        raise ValueError(f"w has {len(w)} rows but scores has {len(scores)}")

    wc = w - w.mean(axis=0)
    z = (scores - scores.mean()) / scores.std()
    cov = wc.T @ wc / len(w)
    lam = ridge * np.trace(cov) / len(cov)
    beta = np.linalg.solve(cov + lam * np.eye(len(cov)), wc.T @ z / len(w))
    d_hat = beta / np.linalg.norm(beta)
    sigma = float((w @ d_hat).std())

    return d_hat.astype(np.float32), sigma


METHODS = ("mean_diff", "ridge")


def orthogonalize(direction, confounds):
    """Remove the span of `confounds` [K, D] from `direction` [D] and renormalize.

    Returns (unit direction, kept). `kept` is the norm of what is left, relative to
    the input: 1.0 = unrelated to the confounds, near 0 = mostly a confound.
    """
    d = np.asarray(direction, dtype=np.float64)
    q, _ = np.linalg.qr(np.asarray(confounds, dtype=np.float64).T)   # [D, K], orthonormal columns
    resid = d - q @ (q.T @ d)
    kept = float(np.linalg.norm(resid) / np.linalg.norm(d))
    return (resid / np.linalg.norm(resid)).astype(np.float32), kept


def fit_directions(out_dir, frac=0.1, confound_scores=None, method="mean_diff", ridge=0.01):
    """One direction per prompt pair, from w.npy and attribute_scores.json in `out_dir`.

    confound_scores: optional {name: scores [N]} for attributes to keep fixed
    (for example gender and age). Their directions are removed from each attribute.
    method: "mean_diff" (top `frac` minus bottom `frac`) or "ridge" (regression normal).
    The confound directions use the same method as the attributes.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Known: {list(METHODS)}")

    def direction(scores):
        if method == "ridge":
            return ridge_direction(w, scores, ridge)
        return mean_diff_direction(w, scores, frac)

    out_dir = Path(out_dir)
    w = np.load(out_dir / "w.npy").astype(np.float64)
    data = json.loads((out_dir / "attribute_scores.json").read_text())
    pairs = [p for p in data["prompts"] if len(p) >= 2 and p[0] in data["scores"]]

    confound_names = list(confound_scores or {})
    confound_dirs = np.stack([direction(confound_scores[n])[0] for n in confound_names]) \
        if confound_names else np.zeros((0, w.shape[1]), dtype=np.float32)

    out = {k: [] for k in ("directions", "sigma", "corr", "kept", "directions_raw", "sigma_raw")}
    for p in pairs:
        s = np.asarray(data["scores"][p[0]])
        d_raw, sigma_raw = direction(s)
        d_hat, kept = orthogonalize(d_raw, confound_dirs) if confound_names else (d_raw, 1.0)
        out["directions"].append(d_hat)
        out["sigma"].append((w @ d_hat).std())
        out["corr"].append(np.corrcoef(w @ d_hat, s)[0, 1])   # how well the direction explains the score
        out["kept"].append(kept)
        out["directions_raw"].append(d_raw)
        out["sigma_raw"].append(sigma_raw)

    return {
        "directions": np.stack(out["directions"]),                   # [P, D], unit, confounds removed
        "sigma": np.array(out["sigma"], dtype=np.float32),           # [P]
        "corr": np.array(out["corr"], dtype=np.float32),             # [P]
        "kept": np.array(out["kept"], dtype=np.float32),             # [P]
        "directions_raw": np.stack(out["directions_raw"]),           # [P, D], before removing confounds
        "sigma_raw": np.array(out["sigma_raw"], dtype=np.float32),   # [P]
        "confound_names": np.array(confound_names, dtype=str),
        "confound_directions": confound_dirs.astype(np.float32),     # [K, D]
        "targets": np.array([p[0] for p in pairs]),
        "neutrals": np.array([p[1] for p in pairs]),
        "method": np.array(method),
        "frac": np.float32(frac),
        "ridge": np.float32(ridge),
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
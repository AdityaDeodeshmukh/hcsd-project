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

method="svm" fits a linear SVM that separates the top `top_frac` of the scores from
the bottom `bottom_frac` and uses the normal of its hyperplane as the direction
(as in InterFaceGAN). The two fractions are independent and `svm_c` sets the margin
softness.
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


def svm_direction(w, scores, top_frac=0.1, bottom_frac=0.1, C=1.0):
    """Unit normal of a linear SVM separating the top from the bottom of `scores`. Returns (d_hat [D], sigma).

    The top `top_frac` of the latents are the positive class and the bottom `bottom_frac`
    the negative class, so the normal points towards higher scores. The hyperplane is
    fitted on those latents only; sigma is the spread of all of `w` along the normal.
    """
    from sklearn.svm import LinearSVC   # imported here so the other methods do not need scikit-learn

    w = np.asarray(w, dtype=np.float64)
    scores = np.asarray(scores)
    if len(w) != len(scores):
        raise ValueError(f"w has {len(w)} rows but scores has {len(scores)}")
    for name, f in (("top_frac", top_frac), ("bottom_frac", bottom_frac)):
        if not 0 < f < 1:
            raise ValueError(f"{name} must be in (0, 1), got {f}")

    k_top = max(1, int(round(top_frac * len(scores))))
    k_bottom = max(1, int(round(bottom_frac * len(scores))))
    if k_top + k_bottom > len(scores):
        raise ValueError("top_frac + bottom_frac select more latents than there are")
    order = np.argsort(scores)
    x = np.concatenate([w[order[-k_top:]], w[order[:k_bottom]]])
    y = np.concatenate([np.ones(k_top), np.zeros(k_bottom)])

    svm = LinearSVC(C=C, dual="auto", max_iter=100_000).fit(x, y)
    normal = svm.coef_[0]
    d_hat = normal / np.linalg.norm(normal)
    sigma = float((w @ d_hat).std())
    return d_hat.astype(np.float32), sigma


METHODS = ("mean_diff", "ridge", "svm")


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


def fit_directions(out_dir, frac=0.1, confound_scores=None, method="mean_diff", ridge=0.01,
                   top_frac=None, bottom_frac=None, svm_c=1.0):
    """One direction per prompt pair, from w.npy and attribute_scores.json in `out_dir`.

    confound_scores: optional {name: scores [N]} for attributes to keep fixed
    (for example gender and age). Their directions are removed from each attribute.
    method: "mean_diff" (top `frac` minus bottom `frac`), "ridge" (regression normal) or
    "svm" (normal of a linear SVM between the top `top_frac` and bottom `bottom_frac`;
    both default to `frac`, `svm_c` is the SVM's C).
    The confound directions use the same method as the attributes.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Known: {list(METHODS)}")

    top_frac = frac if top_frac is None else top_frac
    bottom_frac = frac if bottom_frac is None else bottom_frac

    def direction(scores):
        if method == "svm":
            return svm_direction(w, scores, top_frac, bottom_frac, svm_c)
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
        "top_frac": np.float32(top_frac),
        "bottom_frac": np.float32(bottom_frac),
        "svm_c": np.float32(svm_c),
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
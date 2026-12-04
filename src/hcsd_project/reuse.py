"""Reuse generator outputs from an earlier experiment with the same generation settings.

The expensive part of a run is rendering every latent and CLIP-encoding it. Those results
(w.npy, embeddings.npy) only depend on the "generation spec" below, so any completed
experiment with an identical spec can supply them instead of running the generator again.
"""
import json

import yaml

from hcsd_project.config import resolve
from hcsd_project.experiment import SETUP_FILE


def featurizer_name(cfg):
    """The featurizer a run uses: the first entry of cfg["featurizers"], or None."""
    f = cfg.get("featurizers")
    return next(iter(f)) if isinstance(f, dict) and f else None


def generation_spec(cfg, model):
    """Every setting that affects w.npy, images/ and embeddings.npy for `model`."""
    m, r = cfg["models"][model], cfg["run"]
    weights = cfg["weights"][m["weights"]]
    fname = featurizer_name(cfg)
    featurizer = None
    if fname:
        fc = cfg["featurizers"][fname]
        featurizer = {"name": fname, "model": fc.get("model"), "pretrained": fc.get("pretrained")}
    return {
        "type": m["type"],
        "weights": {k: weights.get(k) for k in ("url", "filename", "sha256")},
        "n_latents": r["n_latents"],
        "seed": r["seed"],
        "psi": r["psi"],
        "n_images": r["n_images"],
        "featurizer": featurizer,
    }


def find_source(cfg, model, exclude=None):
    """Most recent completed experiment whose `model` outputs match the current generation spec.

    Returns (experiment_name, model_dir) or None. `exclude` is the current experiment folder.
    """
    want = generation_spec(cfg, model)
    needed = ["w.npy"] + (["embeddings.npy"] if want["featurizer"] else [])
    needed += [f"images/{i:06d}.png" for i in range(min(want["n_images"], want["n_latents"]))]
    matches = []
    for setup_path in resolve(cfg["paths"]["outputs_dir"]).glob(f"*/{SETUP_FILE}"):
        exp_dir = setup_path.parent
        if exclude is not None and exp_dir.resolve() == exclude.resolve():
            continue
        try:
            with open(setup_path) as f:
                setup = yaml.safe_load(f)
            if setup.get("status") != "completed" or model not in setup.get("models", []):
                continue
            if generation_spec(setup["config"], model) != want:
                continue
        except (OSError, yaml.YAMLError, KeyError, TypeError, AttributeError):
            continue   # unreadable or from an older layout: just don't reuse it
        model_dir = exp_dir / model
        if all((model_dir / f).is_file() for f in needed):
            matches.append((setup.get("started_at") or "", setup["name"], model_dir))
    if not matches:
        return None
    _, name, model_dir = max(matches)
    return name, model_dir


def source_prompts(model_dir):
    """The prompts a source's attribute_scores.json was computed with, or None."""
    try:
        with open(model_dir / "attribute_scores.json") as f:
            return json.load(f).get("prompts")
    except (OSError, json.JSONDecodeError):
        return None

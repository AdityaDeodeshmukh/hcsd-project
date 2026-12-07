"""Reuse generator outputs from an earlier experiment with the same generation settings.

The expensive part of a run is rendering every latent and CLIP-encoding it. Those results
(w.npy, w_test.npy, images/, embeddings.npy) only depend on the "generation spec" below, so
any completed experiment with an identical spec can supply them instead of running the
generator again. The same spec is also what guards resuming an interrupted run's saved chunks.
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
    """Every setting that affects w.npy, w_test.npy, images/ and embeddings.npy for `model`.

    Not included, because they don't change those files: `device`, `save_grid`, `chunk_size`,
    the prompts and the score method (the last two only change attribute_scores.json).
    """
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
        "n_test": r.get("n_test") or 0,
        "test_seed": r.get("test_seed") if r.get("n_test") else None,
        "featurizer": featurizer,
    }


def featurizer_score(cfg):
    """The score method the featurizer will use (clip.py defaults to cos_diff)."""
    name = featurizer_name(cfg)
    return cfg["featurizers"][name].get("score", "cos_diff") if name else None


def find_source(cfg, model, exclude=None):
    """Most recent completed experiment whose `model` outputs match the current generation spec.

    Returns (experiment_name, model_dir) or None. `exclude` is the current experiment folder.
    """
    want = generation_spec(cfg, model)
    needed = ["w.npy", "w_avg.npy"] + (["embeddings.npy"] if want["featurizer"] else [])
    if want["n_test"]:
        needed.append("w_test.npy")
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


def load_source_scores(model_dir):
    """The attribute_scores.json of a source experiment as a dict, or None."""
    try:
        with open(model_dir / "attribute_scores.json") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

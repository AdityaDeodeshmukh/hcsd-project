import argparse
import gc
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from hcsd_project.config import load_config, load_text_prompts, resolve
from hcsd_project.experiment import finish_experiment, start_experiment
from hcsd_project.featurizers import load_featurizer
from hcsd_project.generators import load_generator
from hcsd_project.reuse import (
    featurizer_name,
    featurizer_score,
    find_source,
    generation_spec,
    load_source_scores,
)

RENDER_BATCH = 8   # images rendered at once; keeps GPU memory flat


# ----------------------------------------------------------------------------- helpers

def _attribute_prompts(cfg):
    """Prompt pairs from run.prompts_file, or None to keep the featurizer's defaults."""
    path = cfg.get("run", {}).get("prompts_file")
    if not path:
        return None
    try:
        prompts_cfg = load_text_prompts(path)
    except FileNotFoundError:
        return None
    return (prompts_cfg or {}).get("clip", {}).get("attribute_prompt_list") or None


def _load_featurizer(cfg):
    name = featurizer_name(cfg)
    if name is None:
        return None
    featurizer = load_featurizer(cfg, name)
    prompts = _attribute_prompts(cfg)
    if prompts:
        featurizer.attribute_prompt_list = prompts
    return featurizer


def _thumb(pil):
    return np.asarray(pil.resize((256, 256)))


def _save_grid(thumbs, path):
    cols = min(8, len(thumbs))
    rows = [thumbs[i:i + cols] for i in range(0, len(thumbs), cols)]
    rows = [np.concatenate(row + [np.zeros_like(thumbs[0])] * (cols - len(row)), axis=1)
            for row in rows]
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def _save_scores(featurizer, embeddings, out):
    """Attribute scores from embeddings (text features are cached in the featurizer)."""
    scores = featurizer.compute_image_attribute_similarity(embeddings)   # {target: [n floats]}
    with open(out / "attribute_scores.json", "w") as f:
        json.dump({
            "prompts": featurizer.attribute_prompt_list,
            "score": featurizer.score,
            "scores": scores,
            "cosines": featurizer.compute_attribute_cosines(embeddings),
        }, f, indent=2)
    return scores


def _save_npy_atomic(path, array):
    """Write to a temporary file and rename, so a crash never leaves a truncated .npy behind."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _free_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def prepare_chunk_dir(chunk_dir, meta):
    """Reuse saved embedding chunks only if they come from the same latents and featurizer."""
    chunk_dir.mkdir(parents=True, exist_ok=True)
    meta_path = chunk_dir / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise RuntimeError(
            f"{chunk_dir} holds embeddings from a different run "
            f"({meta_path.read_text().strip()}). Delete that folder or use another experiment."
        )
    meta_path.write_text(json.dumps(meta, indent=2))


# ----------------------------------------------------------------------------- one model

def run_model(cfg, name, out=None, reuse=True):
    """Run one model. `out` is its output folder (run_experiment passes <experiment>/<model>).

    With `reuse`, outputs are copied from the latest completed experiment that used the same
    generation settings (see hcsd_project.reuse) instead of running the generator again.
    Otherwise the model is generated in chunks, and chunks saved by an interrupted run of the
    same experiment are picked up again. Returns a dict saying where the outputs came from;
    run_experiment records it in experiment.yaml.
    """
    out = Path(out) if out is not None else resolve(cfg["paths"]["outputs_dir"]) / name
    (out / "images").mkdir(parents=True, exist_ok=True)

    source = find_source(cfg, name, exclude=out.parent) if reuse else None
    if source is not None:
        return _reuse_model(cfg, name, out, *source)
    _generate_model(cfg, name, out)
    return {"generated": True}


def _generate_model(cfg, name, out):
    r = cfg["run"]
    gen = load_generator(cfg, name)
    print(f"[{name}] device={gen.device} w_dim={gen.w_dim} num_ws={gen.num_ws}")
    featurizer = _load_featurizer(cfg)

    n_lat = r["n_latents"]
    n_save = min(r["n_images"], n_lat)   # PNGs/thumbnails only for the first n_save
    chunk = r.get("chunk_size", 500)     # embeddings are written every `chunk` latents
    chunk_dir = out / "embedding_chunks"
    if featurizer is not None:
        # Same fields that decide cross-experiment reuse, plus the chunk size
        prepare_chunk_dir(chunk_dir, {**generation_spec(cfg, name), "chunk_size": chunk})

    w = gen.sample_w(n_lat, r["seed"], r["psi"])
    np.save(out / "w.npy", w.cpu().numpy())
    np.save(out / "w_avg.npy", gen.w_avg.cpu().numpy())

    # Held-out faces for the edit experiments, from their own seed so they are not in w.npy.
    if r.get("n_test"):
        if r["test_seed"] == r["seed"]:
            raise ValueError("run.test_seed must differ from run.seed, or the test faces are also in w.npy")
        np.save(out / "w_test.npy", gen.sample_w(r["n_test"], r["test_seed"], r["psi"]).cpu().numpy())

    thumbs = []
    embedding_chunks = []

    for start in tqdm(range(0, n_lat, chunk), desc=f"[{name}] generating", unit="chunk"):
        stop = min(start + chunk, n_lat)
        chunk_path = chunk_dir / f"{start:06d}.npy"

        # Finished in an earlier, interrupted run: reuse it, so a crash loses at most one chunk.
        if featurizer is not None and chunk_path.exists():
            embedding_chunks.append(np.load(chunk_path))
            for i in range(start, min(stop, n_save)):
                thumbs.append(_thumb(Image.open(out / "images" / f"{i:06d}.png")))
            continue

        feats = []
        for b in range(start, stop, RENDER_BATCH):
            imgs = gen.synthesize(w[b:min(b + RENDER_BATCH, stop)]).numpy()

            for i, im in enumerate(imgs, b):
                if i < n_save:
                    pil = Image.fromarray(im)
                    pil.save(out / "images" / f"{i:06d}.png")
                    thumbs.append(_thumb(pil))

            # One batched CLIP forward pass per render batch
            if featurizer is not None:
                feats.append(featurizer.encode_images(list(imgs)).cpu().numpy())

        if featurizer is not None:
            embedding_chunks.append(np.vstack(feats))
            _save_npy_atomic(chunk_path, embedding_chunks[-1])

    if r.get("save_grid", True) and thumbs:
        _save_grid(thumbs, out / "grid.png")

    if embedding_chunks:
        all_embeddings = np.vstack(embedding_chunks)            # [n_lat, D], row k <-> w[k]
        np.save(out / "embeddings.npy", all_embeddings)
        scores = _save_scores(featurizer, all_embeddings, out)
        print(f"[{name}] saved embeddings {all_embeddings.shape} and {len(scores)} attribute score(s)")

    print(f"[{name}] saved {n_lat} latents and {n_save} images to {out}")

    del gen, featurizer   # free GPU memory before the next model
    _free_gpu()


def _reuse_model(cfg, name, out, src_name, src):
    """Copy generator outputs from `src`; compute only what the current settings change."""
    r = cfg["run"]
    print(f"[{name}] same generation settings as experiment '{src_name}': reusing its outputs")
    copied, computed = [], []

    files = ["w.npy", "w_avg.npy"] + (["w_test.npy"] if r.get("n_test") else [])
    for f in files:
        shutil.copy2(src / f, out / f)
    copied += files

    # n_images is part of the generation spec, so the source has exactly these images
    n_save = min(r["n_images"], r["n_latents"])
    for i in range(n_save):
        shutil.copy2(src / "images" / f"{i:06d}.png", out / "images" / f"{i:06d}.png")
    if n_save:
        copied.append(f"images ({n_save})")

    if r.get("save_grid", True) and n_save:
        thumbs = [_thumb(Image.open(out / "images" / f"{i:06d}.png")) for i in range(n_save)]
        _save_grid(thumbs, out / "grid.png")
        computed.append("grid.png")

    # Embeddings depend only on the generation spec; scores also on the prompts and score method
    if featurizer_name(cfg) is not None:
        shutil.copy2(src / "embeddings.npy", out / "embeddings.npy")
        copied.append("embeddings.npy")
        prompts = _attribute_prompts(cfg)
        old = load_source_scores(src) or {}
        if prompts and old.get("prompts") == prompts and old.get("score") == featurizer_score(cfg) \
                and "cosines" in old:
            shutil.copy2(src / "attribute_scores.json", out / "attribute_scores.json")
            copied.append("attribute_scores.json")
        else:
            featurizer = _load_featurizer(cfg)
            _save_scores(featurizer, np.load(out / "embeddings.npy"), out)
            computed.append("attribute_scores.json")
            del featurizer
            _free_gpu()

    print(f"[{name}] copied {copied}, computed {computed} -> {out}")
    return {"reused_from": src_name, "copied": copied, "computed": computed}


# ----------------------------------------------------------------------------- experiment

def run_experiment(cfg, experiment=None, reuse=True, resume=False):
    """Run every model in cfg["run"]["models"] into <outputs_dir>/<experiment>/<model>/.

    The experiment setup (config, prompts, git state, command) is written to
    <outputs_dir>/<experiment>/experiment.yaml, along with where each model's outputs came
    from (generated, or reused from an earlier experiment). With `resume`, an experiment that
    did not finish is continued from the chunks it already saved. Returns the experiment folder.
    """
    exp_dir, setup = start_experiment(cfg, experiment, resume)
    print(f"experiment: {setup['name']}  ->  {exp_dir}" + ("  (resuming)" if resume else ""))
    setup["sources"] = {}
    try:
        for name in cfg["run"]["models"]:
            setup["sources"][name] = run_model(cfg, name, exp_dir / name, reuse)
    except BaseException as e:   # also record Ctrl-C as an interrupted run
        finish_experiment(exp_dir, setup, "failed" if isinstance(e, Exception) else "interrupted", e)
        raise
    finish_experiment(exp_dir, setup)
    return exp_dir


def main(argv=None):
    p = argparse.ArgumentParser(prog="hcsd-project", description=__doc__)
    p.add_argument("--config", help="path to a YAML config (default: configs/config.yaml)")
    p.add_argument("--set", action="append", default=[], dest="overrides",
                   help="override a value, e.g. --set run.n_images=4")
    p.add_argument("--models", nargs="+", help="shortcut for --set run.models=[...]")
    p.add_argument("-e", "--experiment",
                   help="experiment name; outputs go to <outputs_dir>/<name>/ (default: timestamp)")
    p.add_argument("--resume", action="store_true",
                   help="continue the unfinished experiment given by -e from its saved chunks "
                        "(a completed experiment is never touched)")
    p.add_argument("--no-reuse", action="store_true",
                   help="always run the generator, even if an earlier experiment has the same "
                        "generation settings")
    p.add_argument("--list", action="store_true", help="list configured models and exit")
    p.add_argument("--download-only", action="store_true",
                   help="fetch the weights of the selected models, print checksums, and exit")
    args = p.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    if args.models:
        cfg["run"]["models"] = args.models

    if args.list:
        for name, m in cfg["models"].items():
            print(f"{name}\t{m['type']}\t{m['weights']}")
        return

    names = cfg["run"]["models"]
    print(f"config: {cfg['_config_path']}  models: {names}")

    if args.download_only:
        from hcsd_project.download_models import _sha256, ensure_weights
        for name in names:
            w = cfg["models"][name]["weights"]
            path = ensure_weights(cfg, w)
            print(f"{w}: {path}  sha256={_sha256(path)}")
        return

    run_experiment(cfg, args.experiment, reuse=not args.no_reuse, resume=args.resume)


if __name__ == "__main__":
    main()

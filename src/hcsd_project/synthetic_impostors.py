import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from hcsd_project.config import load_config, resolve
from hcsd_project.experiment import default_experiment_name, finish_experiment, start_experiment
from hcsd_project.generators import load_generator
from hcsd_project.identity import FaceIdentity, ensure_elasticface

BATCH = 16
SYNTH_BATCH = 2
THUMB = 128


def impostor_stats(E, thresholds, n_boot=1000, seed=0):
    E = np.asarray(E, dtype=np.float64)
    n = len(E)
    S = E @ E.T
    i, j = np.triu_indices(n, 1)
    scores = S[i, j]
    rng = np.random.default_rng(seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(n_boot)]

    above = {}
    for fmr, t in thresholds.items():
        hits = scores >= t
        boots = []
        for idx in boot_idx:
            keep = np.triu(idx[:, None] != idx[None, :], 1)
            boots.append(float((S[np.ix_(idx, idx)][keep] >= t).mean()))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        above[fmr] = dict(threshold=float(t), lfw_fmr=float(fmr), pairs_above=int(hits.sum()),
                          fraction_above=float(hits.mean()), ci95=[float(lo), float(hi)])

    order = np.argsort(scores)[::-1]
    return dict(
        n_faces=n,
        n_pairs=int(len(scores)),
        score_mean=float(scores.mean()),
        score_p99=float(np.quantile(scores, 0.99)),
        score_max=float(scores.max()),
        above=above,
        top_pairs=[dict(a=int(i[k]), b=int(j[k]), score=round(float(scores[k]), 4)) for k in order[:5]],
    )


def save_top_pairs(thumbs, face_ids, top_pairs, path):
    rows = [np.hstack([thumbs[face_ids[p["a"]]], thumbs[face_ids[p["b"]]]]) for p in top_pairs]
    Image.fromarray(np.vstack(rows)).save(path, quality=90)


def check_model(cfg, name, fid, thresholds, n_faces, n_boot, out):
    out.mkdir(parents=True, exist_ok=True)
    gen = load_generator(cfg, name)
    r = cfg["run"]
    w = gen.sample_w(n_faces, r["test_seed"], r["psi"])
    embs, found, thumbs = [], [], []
    for s in range(0, n_faces, BATCH):
        imgs = list(gen.synthesize(w[s:s + BATCH], batch=SYNTH_BATCH).numpy())
        e, f = fid.embed(imgs)
        embs.append(e)
        found.append(f)
        thumbs += [np.asarray(Image.fromarray(im).resize((THUMB, THUMB), Image.LANCZOS)) for im in imgs]
    emb, found = np.concatenate(embs), np.concatenate(found)
    face_ids = np.flatnonzero(found)

    stats = impostor_stats(emb[face_ids], thresholds, n_boot, r["seed"])
    stats["n_faces_rendered"] = int(n_faces)
    stats["n_faces_found"] = int(len(face_ids))
    stats["test_seed"] = r["test_seed"]
    stats["psi"] = r["psi"]
    for p in stats["top_pairs"]:
        p["a"], p["b"] = int(face_ids[p["a"]]), int(face_ids[p["b"]])

    np.save(out / "identity_embeddings.npy", emb)
    save_top_pairs(thumbs, np.arange(n_faces), stats["top_pairs"], out / "top_pairs.jpg")
    (out / "summary.json").write_text(json.dumps(stats, indent=2))

    del gen
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return stats


def run(cfg, threshold_json, n_faces=None, experiment=None, n_boot=1000):
    calib = json.loads(Path(threshold_json).read_text())
    thresholds = {fmr: v["threshold"] for fmr, v in calib["thresholds"].items()}
    n_faces = n_faces or cfg["run"]["n_test"]

    exp_dir, setup = start_experiment(cfg, experiment or f"synthetic-impostors-{default_experiment_name()}")
    print(f"experiment: {setup['name']}  ->  {exp_dir}")
    try:
        models_dir = resolve(cfg["paths"]["models_dir"])
        weights, repo = ensure_elasticface(models_dir, models_dir / "ElasticFace")
        fid = FaceIdentity(weights, repo, device=cfg["run"].get("device"))
        results = {}
        for name in cfg["run"]["models"]:
            stats = check_model(cfg, name, fid, thresholds, n_faces, n_boot, exp_dir / name)
            results[name] = stats
            for fmr, a in stats["above"].items():
                print(f"[{name}] tau={a['threshold']:.3f} (LFW FMR {fmr}): {a['pairs_above']}/{stats['n_pairs']} "
                      f"pairs above = {a['fraction_above']:.2e}, 95% CI [{a['ci95'][0]:.2e}, {a['ci95'][1]:.2e}]")
        summary = dict(threshold_source=str(threshold_json), identity_model=calib.get("model"),
                       thresholds=thresholds, models=results)
        (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    except BaseException as e:
        finish_experiment(exp_dir, setup, "failed" if isinstance(e, Exception) else "interrupted", e)
        raise
    finish_experiment(exp_dir, setup)
    print(f"saved summary.json to {exp_dir}")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m hcsd_project.synthetic_impostors",
        description="Check how often pairs of different generated faces pass the LFW verification threshold.",
    )
    p.add_argument("--threshold-json", required=True, help="threshold.json from the LFW calibration")
    p.add_argument("--config", help="path to a YAML config (default: configs/default_config.yaml)")
    p.add_argument("--set", action="append", default=[], dest="overrides",
                   help="override a config value, e.g. --set run.psi=0.7")
    p.add_argument("--models", nargs="+", help="shortcut for --set run.models=[...]")
    p.add_argument("--n-faces", type=int, default=200,
                   help="generated faces to compare; the first run.n_test of them are the sweep's test faces")
    p.add_argument("--n-boot", type=int, default=1000, help="bootstrap rounds over faces")
    p.add_argument("-e", "--experiment", help="experiment name (default: synthetic-impostors-<timestamp>)")
    args = p.parse_args(argv)

    overrides = list(args.overrides)
    if args.models:
        overrides.append(f"run.models=[{', '.join(args.models)}]")
    cfg = load_config(args.config, overrides)
    run(cfg, args.threshold_json, args.n_faces, args.experiment, args.n_boot)


if __name__ == "__main__":
    main()

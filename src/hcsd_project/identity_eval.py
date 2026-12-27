import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from hcsd_project.config import load_config
from hcsd_project.directions import edit_wplus, load_directions
from hcsd_project.experiment import default_experiment_name, finish_experiment, start_experiment
from hcsd_project.featurizers import load_featurizer
from hcsd_project.generators import load_generator
from hcsd_project.identity import FaceIdentity, identity_threshold

DEFAULT_ALPHAS = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8]
BATCH = 8
SYNTH_BATCH = 2


def edit_budget(alphas, id_cos, threshold):
    kept = np.nan_to_num(np.asarray(id_cos, dtype=np.float64), nan=-np.inf) >= threshold
    if kept.all():
        return float(alphas[-1]), True
    first_drop = int(np.argmin(kept))
    return (float(alphas[first_drop - 1]) if first_drop > 0 else float("nan")), False


def summarize(alphas, id_cos, delta_clip, thresholds):
    alphas = list(map(float, alphas))
    usable = np.isfinite(id_cos[0])
    sims, gaps = id_cos[:, usable], delta_clip[:, usable]
    out = dict(
        alphas=alphas,
        n_faces=int(usable.sum()),
        id_cos_median=[float(np.nanmedian(s)) if np.isfinite(s).any() else None for s in sims],
        delta_clip_mean=[float(np.nanmean(g)) if np.isfinite(g).any() else None for g in gaps],
        identity_kept_rate={},
        budget={},
    )
    for fmr, t in thresholds.items():
        out["identity_kept_rate"][fmr] = [float((np.nan_to_num(s, nan=-np.inf) >= t).mean()) for s in sims]
        per_face = [edit_budget(alphas, sims[:, i], t) for i in range(sims.shape[1])]
        values = np.array([b for b, _ in per_face], dtype=np.float64)
        out["budget"][fmr] = dict(
            median=float(np.nanmedian(values)) if np.isfinite(values).any() else None,
            mean=float(np.nanmean(values)) if np.isfinite(values).any() else None,
            censored_fraction=float(np.mean([c for _, c in per_face])),
            per_face=[None if not np.isfinite(b) else b for b in values.tolist()],
        )
    return out


def measure(gen, fid, clip, ws, pairs):
    imgs = list(gen.synthesize(ws, batch=SYNTH_BATCH).numpy())
    emb, _ = fid.embed(imgs)
    gaps = np.full((len(pairs), len(imgs)), np.nan)
    if clip is not None:
        scores = clip.compute_image_attribute_similarity(clip.encode_images(imgs), pairs, "cos_diff")
        gaps = np.array([scores[p[0]] for p in pairs], dtype=np.float64)
    return emb, gaps


def run(cfg, directions_path, w_test_path=None, alphas=None, n_faces=None, model="stylegan2-ffhq",
        use_clip=True, experiment=None, resume=False):
    alphas = sorted(float(a) for a in (alphas or DEFAULT_ALPHAS))
    if alphas[0] != 0 or any(a < 0 for a in alphas):
        raise ValueError("alphas must start at 0 and be non-negative")

    directions_path = Path(directions_path)
    w_test_path = Path(w_test_path) if w_test_path else directions_path.parent / "w_test.npy"
    dirs = load_directions(directions_path)
    w_test = np.load(w_test_path).astype(np.float32)[:n_faces]
    thresholds = {"0.001": identity_threshold(cfg, 1e-3), "0.0001": identity_threshold(cfg, 1e-4)}
    groups = {"all": None, **{k: tuple(v) for k, v in cfg["models"][model].get("layer_groups", {}).items()}}

    exp_dir, setup = start_experiment(cfg, experiment or f"identity-eval-{default_experiment_name()}", resume=resume)
    print(f"experiment: {setup['name']}  ->  {exp_dir}")
    try:
        chunk_dir = exp_dir / "chunks"
        chunk_dir.mkdir(exist_ok=True)
        meta = dict(model=model, directions=str(directions_path), w_test=str(w_test_path), n_faces=len(w_test),
                    alphas=alphas, targets=[str(t) for t in dirs["targets"]], clip=use_clip)
        meta_path = chunk_dir / "meta.json"
        if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
            raise RuntimeError(f"{chunk_dir} was made with other settings. Use a new experiment name.")
        meta_path.write_text(json.dumps(meta, indent=2))

        gen = load_generator(cfg, model)
        fid = FaceIdentity.from_config(cfg)
        clip = load_featurizer(cfg, "clip") if use_clip else None
        groups["all"] = (0, gen.num_ws)
        w = torch.from_numpy(w_test)

        pairs = [[str(t), str(n)] for t, n in zip(dirs["targets"], dirs["neutrals"])]
        orig = [measure(gen, fid, clip, w[s:s + BATCH], pairs) for s in range(0, len(w), BATCH)]
        orig_emb = np.concatenate([e for e, _ in orig])
        orig_gaps = np.concatenate([g for _, g in orig], axis=1)
        found = np.isfinite(orig_emb[:, 0])
        print(f"faces found in the originals: {int(found.sum())}/{len(w)}")

        rows, summary = [], dict(model=model, thresholds=thresholds, directions=str(directions_path),
                                 n_faces=int(len(w)), results=[])
        for k, (target, neutral) in enumerate(pairs):
            gap0 = orig_gaps[k]
            for g, layers in groups.items():
                path = chunk_dir / f"{k}_{g}.npz"
                if path.exists():
                    z = np.load(path)
                    id_cos, gaps = z["id_cos"], z["clip_gap"]
                else:
                    id_cos = np.full((len(alphas), len(w)), np.nan)
                    gaps = np.full((len(alphas), len(w)), np.nan)
                    for a_i, alpha in enumerate(tqdm(alphas, desc=f"{target[-25:]} / {g}")):
                        if alpha == 0:
                            id_cos[a_i] = np.where(found, 1.0, np.nan)
                            gaps[a_i] = gap0
                            continue
                        for s in range(0, len(w), BATCH):
                            ws = edit_wplus(w[s:s + BATCH], dirs["directions"][k], dirs["sigma"][k], alpha,
                                            layers, gen.num_ws)
                            emb, gap = measure(gen, fid, clip, ws, [[target, neutral]])
                            id_cos[a_i, s:s + BATCH] = (emb * orig_emb[s:s + BATCH]).sum(1)
                            gaps[a_i, s:s + BATCH] = gap[0]
                    np.savez(path, id_cos=id_cos, clip_gap=gaps)

                delta = gaps - gap0[None, :]
                for a_i, alpha in enumerate(alphas):
                    for f in range(len(w)):
                        rows.append(dict(model=model, attribute=target, layer_group=g, alpha=alpha, face=f,
                                         id_cos=id_cos[a_i, f], kept_fmr_1e3=bool(id_cos[a_i, f] >= thresholds["0.001"]),
                                         kept_fmr_1e4=bool(id_cos[a_i, f] >= thresholds["0.0001"]),
                                         clip_gap=gaps[a_i, f], delta_clip=delta[a_i, f]))
                s = summarize(alphas, id_cos, delta, thresholds)
                summary["results"].append(dict(attribute=target, layer_group=g, layers=list(layers), **s))
                b = s["budget"]["0.001"]
                print(f"[{target[-30:]:>30s} | {g:6s}] median budget {b['median']} "
                      f"(never dropped: {b['censored_fraction']:.0%}) | kept at alpha={alphas[-1]:g}: "
                      f"{s['identity_kept_rate']['0.001'][-1]:.0%}")

        with open(exp_dir / "results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    except BaseException as e:
        finish_experiment(exp_dir, setup, "failed" if isinstance(e, Exception) else "interrupted", e)
        raise
    finish_experiment(exp_dir, setup)
    print(f"saved results.csv and summary.json to {exp_dir}")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m hcsd_project.identity_eval",
        description="Edit the test faces along each direction and measure identity preservation and edit success.",
    )
    p.add_argument("--directions", required=True, help="directions_final.npz")
    p.add_argument("--w-test", help="w_test.npy (default: next to the directions file)")
    p.add_argument("--alphas", nargs="+", type=float, help=f"edit strengths in sigma units (default: {DEFAULT_ALPHAS})")
    p.add_argument("--n-faces", type=int, help="use only the first N test faces")
    p.add_argument("--model", default="stylegan2-ffhq")
    p.add_argument("--no-clip", action="store_true", help="skip the CLIP edit-success score")
    p.add_argument("-e", "--experiment", help="experiment name (default: identity-eval-<timestamp>)")
    p.add_argument("--resume", action="store_true", help="continue an interrupted experiment (needs -e)")
    p.add_argument("--config", help="path to a YAML config (default: configs/default_config.yaml)")
    p.add_argument("--set", action="append", default=[], dest="overrides", help="override a config value")
    args = p.parse_args(argv)

    cfg = load_config(args.config, args.overrides + [f"run.models=[{args.model}]"])
    run(cfg, args.directions, args.w_test, args.alphas, args.n_faces, args.model, not args.no_clip,
        args.experiment, args.resume)


if __name__ == "__main__":
    main()

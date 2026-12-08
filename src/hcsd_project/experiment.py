"""Experiment bookkeeping: one output folder per experiment, plus a record of how it was run.

Layout:
    <outputs_dir>/<experiment>/
    ├── experiment.yaml     name, status, timestamps, command, git state, prompts, full config
    └── <model_name>/       per-model outputs (images, w.npy, embeddings.npy, ...)
"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from hcsd_project.config import REPO_ROOT, resolve

SETUP_FILE = "experiment.yaml"


def default_experiment_name():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_info():
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return None
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # untracked files are ignored: only edits to tracked code make the commit hash misleading
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }


def _read_prompts(cfg):
    path = cfg.get("run", {}).get("prompts_file")
    if not path:
        return None
    try:
        with open(resolve(path)) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return None


def _write_setup(exp_dir, setup):
    with open(exp_dir / SETUP_FILE, "w") as f:
        yaml.safe_dump(setup, f, sort_keys=False)


def _snapshot(cfg):
    return {
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "git": git_info(),
        "models": list(cfg["run"]["models"]),
        "prompts": _read_prompts(cfg),   # the prompts file lives outside the config, so snapshot it
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }


def start_experiment(cfg, name=None, resume=False):
    """Create the experiment folder and write experiment.yaml. Returns (exp_dir, setup).

    A folder that already exists is never reused for a new run. With `resume=True`, an
    experiment that did not finish (failed, interrupted, or killed while running) is continued
    in place, so the chunks it already saved are kept; a completed one is still refused.
    """
    if resume and not name:
        raise ValueError("Resuming needs the name of the experiment to continue.")
    name = name or default_experiment_name()
    if "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"Experiment name must be a plain folder name, got '{name}'")

    exp_dir = resolve(cfg["paths"]["outputs_dir"]) / name
    if resume:
        return _resume_experiment(cfg, name, exp_dir)

    exp_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        exp_dir.mkdir()   # atomic: fails if the folder exists, so experiments are never overwritten
    except FileExistsError:
        status = _read_setup(exp_dir).get("status")
        hint = (f" It did not finish (status: {status}); pass --resume to continue it."
                if status and status != "completed" else " Pick another name.")
        raise FileExistsError(f"Experiment '{name}' already exists at {exp_dir}.{hint}") from None

    setup = {
        "name": name,
        "status": "running",
        "started_at": _now(),
        "finished_at": None,
        **_snapshot(cfg),
    }
    _write_setup(exp_dir, setup)
    return exp_dir, setup


def _read_setup(exp_dir):
    try:
        with open(exp_dir / SETUP_FILE) as f:
            return yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _resume_experiment(cfg, name, exp_dir):
    setup = _read_setup(exp_dir)
    if not setup:
        raise FileNotFoundError(f"Nothing to resume: no {SETUP_FILE} in {exp_dir}.")
    if setup.get("status") == "completed":
        raise FileExistsError(
            f"Experiment '{name}' is completed and is never overwritten. Pick another name."
        )
    # The new settings replace the old ones. Saved chunks are only reused if the generation
    # settings still match (checked by the chunk metadata), so a changed seed fails loudly.
    resumes = setup.get("resumes", [])
    resumes.append({"at": _now(), "previous_status": setup.get("status")})
    setup.update({"status": "running", "finished_at": None, **_snapshot(cfg), "resumes": resumes})
    setup.pop("error", None)
    _write_setup(exp_dir, setup)
    return exp_dir, setup


def finish_experiment(exp_dir, setup, status="completed", error=None):
    setup["status"] = status
    setup["finished_at"] = _now()
    if error is not None:
        setup["error"] = f"{type(error).__name__}: {error}"
    _write_setup(exp_dir, setup)

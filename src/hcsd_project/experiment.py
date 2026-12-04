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


def start_experiment(cfg, name=None):
    """Create the experiment folder and write experiment.yaml. Returns (exp_dir, setup)."""
    name = name or default_experiment_name()
    if "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"Experiment name must be a plain folder name, got '{name}'")

    exp_dir = resolve(cfg["paths"]["outputs_dir"]) / name
    exp_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        exp_dir.mkdir()   # atomic: fails if the folder exists, so experiments are never overwritten
    except FileExistsError:
        raise FileExistsError(
            f"Experiment '{name}' already exists at {exp_dir}. Pick another name."
        ) from None

    setup = {
        "name": name,
        "status": "running",
        "started_at": _now(),
        "finished_at": None,
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "git": git_info(),
        "models": list(cfg["run"]["models"]),
        "prompts": _read_prompts(cfg),   # the prompts file lives outside the config, so snapshot it
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }
    _write_setup(exp_dir, setup)
    return exp_dir, setup


def finish_experiment(exp_dir, setup, status="completed", error=None):
    setup["status"] = status
    setup["finished_at"] = _now()
    if error is not None:
        setup["error"] = f"{type(error).__name__}: {error}"
    _write_setup(exp_dir, setup)

"""Put one vendored NVIDIA generator on the import path.

StyleGAN2-ADA and StyleGAN3 both ship top-level packages named ``dnnlib``,
``torch_utils``, ``legacy``, and ``training``. Python can only have one of
each loaded. ``activate_repo`` drops the cached copies and puts the requested
tree first, so one process can load both generators.
"""

import sys
from pathlib import Path

_ROOTS = ("dnnlib", "torch_utils", "legacy", "training")


def activate_repo(repo_dir) -> Path:
    repo = Path(repo_dir).resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"Generator repo not found: {repo}")
    for name in list(sys.modules):
        if name.split(".", 1)[0] in _ROOTS:
            del sys.modules[name]
    parent = repo.parent
    kept = []
    for entry in sys.path:
        try:
            resolved = Path(entry).resolve()
        except OSError:
            kept.append(entry)
            continue
        if resolved.parent == parent and resolved != repo:
            continue
        if resolved == repo:
            continue
        kept.append(entry)
    sys.path[:] = kept
    sys.path.insert(0, str(repo))
    return repo

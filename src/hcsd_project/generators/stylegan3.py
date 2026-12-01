import warnings

import numpy as np
import torch

from hcsd_project.config import resolve
from hcsd_project.generators.vendor import activate_repo

# Same fallback message as StyleGAN2-ADA when the CUDA plugin does not build.
warnings.filterwarnings("ignore", message="Failed to build CUDA kernels")


class StyleGAN3:
    """StyleGAN3 generator with the same sampling surface as StyleGAN2-ADA.

    ``sample_w`` returns one W vector per seed. ``synthesize`` accepts that
    vector or a per-layer W+ tensor of shape ``[n, num_ws, w_dim]``. ``num_ws``
    and ``w_dim`` come from the loaded network. The StyleGAN2 coarse / middle /
    fine index groups do not apply here.
    """

    def __init__(self, pkl, repo_dir, device=None):
        activate_repo(repo_dir)
        import dnnlib
        import legacy
        from torch_utils import custom_ops

        custom_ops.verbosity = "none"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with dnnlib.util.open_url(str(pkl)) as f:
            G = legacy.load_network_pkl(f)["G_ema"]
        self.G = G.eval().requires_grad_(False).to(self.device)
        self.z_dim, self.w_dim, self.num_ws = G.z_dim, G.w_dim, G.num_ws
        self.w_avg = self.G.mapping.w_avg

    @classmethod
    def from_config(cls, cfg, name):
        from hcsd_project.download_models import ensure_weights

        m = cfg["models"][name]
        pkl = ensure_weights(cfg, m["weights"])
        return cls(pkl, resolve(m["repo"]), cfg["run"].get("device"))

    @torch.no_grad()
    def sample_w(self, n, seed, psi=1.0):
        """Returns W of shape [n, w_dim]."""
        rng = np.random.RandomState(seed)
        z = torch.from_numpy(rng.randn(n, self.z_dim)).float().to(self.device)
        c = None
        if self.G.c_dim:
            c = torch.zeros([n, self.G.c_dim], device=self.device)
        # update_emas stays off so repeated samples do not move w_avg.
        ws = self.G.mapping(z, c, truncation_psi=psi, update_emas=False)
        return ws[:, 0, :]

    def to_wplus(self, w):
        """[n, w_dim] -> [n, num_ws, w_dim]"""
        return w[:, None, :].repeat(1, self.num_ws, 1)

    @torch.no_grad()
    def synthesize(self, w, batch=8):
        """w: [n, w_dim] or [n, num_ws, w_dim] -> uint8 images [n, H, W, 3]"""
        if w.ndim == 2:
            w = self.to_wplus(w)
        w = w.to(self.device)
        fp32 = self.device.type == "cpu"
        out = []
        for i in range(0, len(w), batch):
            img = self.G.synthesis(
                w[i : i + batch], noise_mode="const", force_fp32=fp32
            )
            img = (img.clamp(-1, 1) + 1) * 127.5
            out.append(img.permute(0, 2, 3, 1).to(torch.uint8).cpu())
        return torch.cat(out)

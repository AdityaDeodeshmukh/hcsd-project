import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from hcsd_project.config import resolve

ELASTICFACE_REPO_URL = "https://github.com/fdbtrs/ElasticFace.git"
ELASTICFACE_DRIVE_FOLDER = "https://drive.google.com/drive/folders/1q3ws_BQLmgXyiy2msvHummXq4pRqc1rx"
ELASTICFACE_FILE = "295672backbone.pth"


def ensure_elasticface(models_dir, repo_dir):
    repo_dir = Path(repo_dir)
    weights = Path(models_dir) / "elasticface_arc" / ELASTICFACE_FILE
    if not repo_dir.exists():
        subprocess.run(["git", "clone", "-q", ELASTICFACE_REPO_URL, str(repo_dir)], check=True)
    if not weights.exists():
        subprocess.run(["gdown", "--folder", ELASTICFACE_DRIVE_FOLDER, "-O", str(weights.parent)], check=True)
    if not weights.exists():
        found = sorted(weights.parent.rglob(ELASTICFACE_FILE))
        if not found:
            raise FileNotFoundError(f"{ELASTICFACE_FILE} not found under {weights.parent}")
        weights = found[0]
    return weights, repo_dir


class FaceIdentity:
    def __init__(self, weights, elasticface_repo, device=None, pad=0.25, det_size=640, detector="buffalo_l"):
        from insightface.app import FaceAnalysis

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pad = pad
        self.app = FaceAnalysis(
            name=detector,
            allowed_modules=["detection"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=0 if self.device.type == "cuda" else -1, det_size=(det_size, det_size))

        repo = str(elasticface_repo)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from backbones.iresnet import iresnet100

        self.model = iresnet100(num_features=512).to(self.device).eval()
        self.model.load_state_dict(torch.load(weights, map_location=self.device, weights_only=True))

    @classmethod
    def from_config(cls, cfg, device=None):
        ic = cfg["identity"]
        models_dir = resolve(cfg["paths"]["models_dir"])
        weights, repo = ensure_elasticface(models_dir, models_dir / "ElasticFace")
        return cls(weights, repo, device=device or cfg["run"].get("device"),
                   pad=ic["pad"], det_size=ic["det_size"], detector=ic["detector"])

    def align(self, img_rgb):
        from insightface.utils import face_align

        bgr = np.ascontiguousarray(np.asarray(img_rgb)[..., ::-1])
        p = int(max(bgr.shape[:2]) * self.pad)
        bgr = cv2.copyMakeBorder(bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        faces = self.app.get(bgr)
        if not faces:
            return None
        centre = np.array([bgr.shape[1], bgr.shape[0]]) / 2
        face = min(faces, key=lambda f: np.linalg.norm((f.bbox[:2] + f.bbox[2:]) / 2 - centre))
        return face_align.norm_crop(bgr, landmark=face.kps, image_size=112)

    @torch.no_grad()
    def embed_crops(self, crops_bgr, batch_size=128):
        out = []
        for s in range(0, len(crops_bgr), batch_size):
            batch = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr[s:s + batch_size]]
            x = torch.from_numpy(np.stack(batch).astype(np.float32)).permute(0, 3, 1, 2).to(self.device)
            x = (x / 255.0 - 0.5) / 0.5
            out.append(torch.nn.functional.normalize(self.model(x), dim=1).cpu())
        return torch.cat(out).numpy()

    def embed(self, images):
        crops = [self.align(im) for im in images]
        found = np.array([c is not None for c in crops], dtype=bool)
        emb = np.full((len(images), 512), np.nan, dtype=np.float32)
        if found.any():
            emb[found] = self.embed_crops([c for c in crops if c is not None])
        return emb, found


def identity_threshold(cfg, fmr=None):
    ic = cfg["identity"]
    return float(ic["thresholds"][float(ic["threshold_fmr"] if fmr is None else fmr)])

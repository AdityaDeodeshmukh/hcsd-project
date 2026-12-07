import numpy as np
import torch
from tqdm.auto import tqdm


def impostor_threshold(S, labels, fmr):
    same = labels[:, None] == labels[None, :]
    n = int((~same).sum())
    m = int(np.floor(fmr * n))
    scores = S.masked_fill(same, float("-inf")).flatten()
    return float(torch.topk(scores, m + 1).values[-1]), n // 2


def genuine_scores(S, labels):
    same = torch.triu(labels[:, None] == labels[None, :], diagonal=1)
    return S[same]


def impostor_sample(S, labels, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    lab = labels.cpu()
    i = torch.randint(len(lab), (n,), generator=g)
    j = torch.randint(len(lab), (n,), generator=g)
    keep = lab[i] != lab[j]
    return S[i[keep].to(S.device), j[keep].to(S.device)]


def bootstrap_thresholds(E, labels, fmrs, n_boot, seed=0, progress=True):
    g = torch.Generator().manual_seed(seed)
    lab = labels.cpu()
    order = torch.argsort(lab)
    counts = torch.bincount(lab)
    starts = torch.cumsum(counts, 0) - counts
    n_people = len(counts)
    out = {f: [] for f in fmrs}
    for _ in tqdm(range(n_boot), desc="bootstrap", disable=not progress):
        pick = torch.randint(n_people, (n_people,), generator=g).tolist()
        idx = torch.cat([order[starts[p]:starts[p] + counts[p]] for p in pick]).to(E.device)
        Eb = E[idx]
        Sb = Eb @ Eb.T
        for f in fmrs:
            out[f].append(impostor_threshold(Sb, labels[idx], f)[0])
    return {f: np.array(v) for f, v in out.items()}

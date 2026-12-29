"""Leakage-safe split: whole geometry clusters are held out, and one family is unseen."""
import numpy as np
from sklearn.cluster import KMeans
from .geometry.cells import PARAMS, SHAPE_DIM

OOD_FAMILY = "slot_ring"


def make(df, seed=0, k=40, frac=(0.70, 0.12, 0.18)):
    """Returns an array of 'train' / 'val' / 'test' / 'ood'."""
    rng = np.random.default_rng(seed)
    out = np.full(len(df), "ood", object)
    for fam, g in df.groupby("family"):
        if fam == OOD_FAMILY:
            continue
        n = len(PARAMS[fam])
        c = KMeans(min(k, len(g) // 5), n_init=3, random_state=seed).fit_predict(g[[f"u{i}" for i in range(n)]].values)
        o = rng.permutation(c.max() + 1)
        cum = np.cumsum(np.bincount(c)[o]) / len(g)
        lab = {j: ("train" if q <= frac[0] else "val" if q <= frac[0] + frac[1] else "test") for j, q in zip(o, cum)}
        out[df.index.get_indexer(g.index)] = [lab[i] for i in c]
    return out

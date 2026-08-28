"""RSADissimilarity (Kriegeskorte 2008)."""
import numpy as np


class RSADissimilarity:
    name = "rsa_dissimilarity"

    def __init__(self):
        pass

    def compute(self, data, design_matrix, meta=None):
        if meta is None or "block_labels" not in meta:
            raise ValueError("requires meta['block_labels']")
        labels = np.asarray(meta["block_labels"])
        Xd = np.asarray(data, float)
        patterns = np.array([Xd[np.abs(design_matrix[:, b]) > 1e-9].mean(axis=0)
                             if np.abs(design_matrix[:, b]).any() else Xd[b]
                             for b in range(len(labels))])
        diss = []
        for i in range(len(patterns)):
            for j in range(i + 1, len(patterns)):
                if labels[i] != labels[j]:
                    r = np.corrcoef(patterns[i], patterns[j])[0, 1]
                    diss.append(1.0 - r if r == r else 1.0)
        return float(np.mean(diss)) if diss else 0.0, None, {"n_pairs": len(diss)}

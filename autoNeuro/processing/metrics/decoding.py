"""DecodingAccuracy - online LDA (LaConte 2007; deBettencourt 2015)."""
import numpy as np


class DecodingAccuracy:
    name = "decoding_accuracy"

    def __init__(self, n_burn_in=5):
        self.n_burn_in = n_burn_in

    def compute(self, data, design_matrix, meta=None):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        if meta is None or "block_labels" not in meta:
            raise ValueError("requires meta['block_labels']")
        labels = np.asarray(meta["block_labels"])
        Xd = np.asarray(data, float)
        patterns = np.array([Xd[np.abs(design_matrix[:, b]) > 1e-9].mean(axis=0)
                             if np.abs(design_matrix[:, b]).any() else Xd[b]
                             for b in range(len(labels))])
        clf = LinearDiscriminantAnalysis()
        train = np.arange(min(self.n_burn_in, len(patterns)))
        clf.fit(patterns[train], labels[train])
        acc = clf.predict(patterns) == labels
        return float(np.mean(acc[self.n_burn_in:])), None, {"acc": acc.tolist()}

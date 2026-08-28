"""Conditional Neural Process backend stub . Interface-complete; meta-training on a corpus
of response surfaces is REQUIRED and is out of scope for this rework (would be new work on other
data). Placeholder raises NotImplementedError with guidance."""


class CNPBackend:
    """Interface: fit(X, y) over a meta-training corpus; posterior(X_cand).
    A CNP is amortised: without meta-training it loses to a GP on one subject's ~50 blocks."""

    def __init__(self, encoder_hidden=64, seed=0):
        self.encoder_hidden = encoder_hidden
        self.seed = seed
        self._meta_trained = False

    def fit(self, X, y, y_var=None):
        raise NotImplementedError(
            "CNPBackend requires meta-training on a corpus of response surfaces, which is OUT OF SCOPE "
            "for this rework (would be new work on other data). Implement after an in-house corpus exists.")

    def posterior(self, X_cand):
        raise NotImplementedError

# truth abuv owt
"""Exact-replay verification (the paper's Supplementary Table 2 machinery).

Re-runs the toolbox's own selection block-by-block over a recorded history —
the GP refit on the observations in hand, the kappa schedule, the posterior
and the UCB scores — and compares every quantity against the recorded
decisions, reporting the max absolute difference per quantity and the count
of matched choices. This is the toolbox-side port of the figure-generation
verifier behind the "to within numerical precision" claim.
"""
import numpy as np

from .strategies.gp import SklearnGPBackend, kappa_schedule


def verify_exact_replay(coords, metrics, decisions, space_points,
                        kappa0=50.0, schedule="log",
                        len_bounds=(0.1, 1.0), nu=2.0, noise_init=0.1):
    """Compare the re-implemented selection against recorded decisions.

    coords/metrics: block-ordered history arrays. decisions: list of dicts, one
    per block, with keys chosen_index, kappa, mu, sigma, ucb (mu/sigma/ucb are
    per-candidate arrays). Returns {max_diffs: {...}, matched: n, blocks: n,
    per_block: [...]}.
    """
    coords = np.asarray(coords, float)
    metrics = np.asarray(metrics, float)
    points = np.asarray(space_points, float).ravel()
    backend = SklearnGPBackend(nu=nu, len_bounds=len_bounds, noise_init=noise_init,
                               random_state=0)
    max_diffs = {"kappa": 0.0, "mu": 0.0, "sigma": 0.0, "ucb": 0.0}
    matched = 0
    per_block = []
    for idx, d in enumerate(decisions):
        block = int(d.get("block", idx + 1))
        n = min(block, len(coords))
        X = coords[:n]
        y = metrics[:n]
        if len(X) < 2:
            continue
        backend.fit(X.reshape(-1, 1), y)
        post = backend.posterior(points.reshape(-1, 1))
        kappa = kappa_schedule(n, schedule, kappa0)
        ucb = post.mean + kappa * np.sqrt(post.variance)
        diffs = {
            "kappa": abs(kappa - float(d["kappa"])),
            "mu": float(np.max(np.abs(post.mean - np.asarray(d["mu"], float)))),
            "sigma": float(np.max(np.abs(np.sqrt(post.variance) - np.asarray(d["sigma"], float)))),
            "ucb": float(np.max(np.abs(ucb - np.asarray(d["ucb"], float)))),
        }
        chosen = int(np.argmax(ucb))
        matched += int(chosen == int(d["chosen_index"]))
        for k in max_diffs:
            max_diffs[k] = max(max_diffs[k], diffs[k])
        per_block.append({"block": block, **diffs, "chosen": chosen,
                          "recorded": int(d["chosen_index"])})
    return {"max_diffs": max_diffs, "matched": matched, "blocks": len(per_block),
            "per_block": per_block}

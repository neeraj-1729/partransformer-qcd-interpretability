"""Match SAE latents to known observables.

For each latent we report
- the single named observable with the largest |Spearman correlation|,
- R^2 of a cross-validated ridge regression of the latent on the full EFP
  basis (how much of it is a linear IRC-safe observable),
- the same with the IRC-unsafe observables added (how much the unsafe
  information adds).
Latents with low R^2 on everything are the candidates for physics the known
observables do not capture.
"""
import numpy as np


def _rank(a):
    return np.argsort(np.argsort(a, axis=0), axis=0).astype(float)


def spearman(x, Y):
    """|Spearman correlation| between x (N,) and each column of Y (N, K)."""
    rx = _rank(x[:, None])[:, 0]
    rY = _rank(Y)
    rx -= rx.mean()
    rY -= rY.mean(0)
    den = np.sqrt((rx ** 2).sum() * (rY ** 2).sum(0))
    return np.abs(np.divide(rx @ rY, den, out=np.zeros(Y.shape[1]), where=den > 0))


def ridge_r2(y, X, alphas=(1e-2, 1e-1, 1, 10, 100, 1000), folds=5, seed=0):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    # Shuffled folds: jets are stored grouped by class, so contiguous folds
    # would hold out whole classes.
    cv = KFold(folds, shuffle=True, random_state=seed)
    return float(np.mean(cross_val_score(model, X, y, cv=cv, scoring="r2")))


def match_latents(z, named, efp, min_active=0.005, max_latents=None):
    """Return one row per latent active on at least `min_active` of jets.

    z: (N, L) latent activations; named: dict of (N,) observables;
    efp: (N, n_efp) EFP basis. EFPs are log-transformed (they span orders of
    magnitude) before the regression.
    """
    names = list(named)
    Y = np.stack([named[n] for n in names], axis=1)
    log_efp = np.log(np.clip(efp, 1e-12, None))
    unsafe = np.stack([named[n] for n in names if n.startswith("n_") or n == "ptd"], axis=1)
    freq = (z > 0).mean(0)
    order = np.argsort(-freq)
    rows = []
    for li in order[:max_latents]:
        if freq[li] < min_active:
            break
        y = z[:, li]
        rho = spearman(y, Y)
        best = int(np.argmax(rho))
        rows.append(dict(
            latent=int(li),
            frequency=float(freq[li]),
            best_observable=names[best],
            best_spearman=float(rho[best]),
            r2_efp=ridge_r2(y, log_efp),
            r2_efp_plus_unsafe=ridge_r2(y, np.hstack([log_efp, unsafe])),
        ))
    return rows

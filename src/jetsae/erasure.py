"""Linear concept erasure (LEACE) and the matched random-subspace null.

LEACE (Belrose et al., "LEACE: Perfect linear concept erasure in closed form",
arXiv:2306.03819): with W = Sigma_xx^{-1/2} (pseudo-inverse square root), W+ its
pseudo-inverse and P the orthogonal projection onto the column space of
W Sigma_xz, the eraser is r(x) = x - W+ P W (x - mu). In row-vector form
r(x) = x - (x - mu) A with A = W P W+. Afterwards Cov(r(X), Z) = 0, so no linear
predictor of Z beats a constant on the fitting distribution. Same formula as the
reference `concept-erasure` package with shrinkage and the trace constraint off.

The null erases a random subspace of the same rank in the same whitened
coordinates (P replaced by Q Q^T). Its directions are drawn with covariance
W B W, where B is the between-group covariance of X (covariance of the group
means, weighted by rows). A concept shared by all tokens of a jet can only
correlate with between-jet variation, so the null must live there too: drawn
uniformly, it falls mostly on within-jet (token-to-token) variation and is
too weak. For groups of one row (jet-level hooks), B = Sigma_xx and the null is
uniform over the whitened support.

Statistics are accumulated from per-group sums: rows of X (particle tokens)
come in groups (jets) that share one concept value, so token-level erasers are
fitted without storing tokens. Jet-level activations are groups of one row.
"""
import numpy as np


class Moments:
    """Running first and second moments of X, kept per group for Sigma_xz."""

    def __init__(self, d):
        self.d = d
        self.n = 0
        self.sum_x = np.zeros(d)
        self.xx = np.zeros((d, d))
        self._sums = []
        self._counts = []

    def add_groups(self, group_sums, group_counts, xx):
        """group_sums: (G, d) row sums per group; group_counts: (G,) rows per group;
        xx: (d, d) sum of x x^T over all rows of these groups."""
        group_counts = np.asarray(group_counts, dtype=np.float64)
        self.n += group_counts.sum()
        self.sum_x += group_sums.sum(0)
        self.xx += xx
        self._sums.append(np.asarray(group_sums, dtype=np.float64))
        self._counts.append(group_counts)

    def add_rows(self, x):
        """Each row its own group."""
        x = np.asarray(x, dtype=np.float64)
        self.add_groups(x, np.ones(len(x)), x.T @ x)

    @property
    def counts(self):
        return np.concatenate(self._counts)

    @property
    def mean_x(self):
        return self.sum_x / self.n

    def cov_xx(self):
        m = self.mean_x
        c = self.xx / self.n - np.outer(m, m)
        return (c + c.T) / 2

    def between_cov(self):
        """Covariance of the group means, weighted by rows per group."""
        sums, counts = np.concatenate(self._sums), self.counts
        m = self.mean_x
        c = (sums / counts[:, None]).T @ sums / self.n - np.outer(m, m)
        return (c + c.T) / 2

    def cov_xz(self, z):
        """z: (G, k) concept per group, in the order groups were added."""
        z = np.asarray(z, dtype=np.float64)
        sums, counts = np.concatenate(self._sums), self.counts
        mean_z = counts @ z / self.n
        return sums.T @ z / self.n - np.outer(self.mean_x, mean_z)

    def standardise_z(self, z):
        """Scale each concept column to unit (row-weighted) variance. This leaves
        the span of W Sigma_xz, and hence exact LEACE, unchanged, but makes the
        singular-value tolerance mean the same for every column."""
        z = np.asarray(z, dtype=np.float64)
        counts = self.counts
        mean = counts @ z / self.n
        var = counts @ (z ** 2) / self.n - mean ** 2
        keep = var > 1e-12
        return (z[:, keep] - mean[keep]) / np.sqrt(var[keep])


class Whitener:
    """W = Sigma^{-1/2} and W+ = Sigma^{1/2} on the support of Sigma."""

    def __init__(self, cov):
        evals, evecs = np.linalg.eigh(cov)
        # Same support threshold as torch.linalg.pinv and the reference package.
        keep = evals > evals[-1] * cov.shape[0] * np.finfo(np.float64).eps
        self.basis = evecs[:, keep]
        lam = evals[keep]
        self.W = (self.basis / np.sqrt(lam)) @ self.basis.T
        self.W_pinv = (self.basis * np.sqrt(lam)) @ self.basis.T

    @property
    def rank(self):
        return self.basis.shape[1]


class Eraser:
    """r(x) = x - (x - mean) A for numpy arrays or torch tensors, last axis = features."""

    def __init__(self, mean, A, rank):
        self.mean, self.A, self.rank = mean, A, rank
        self._torch = {}

    def __call__(self, x):
        if isinstance(x, np.ndarray):
            return (x - (x - self.mean) @ self.A).astype(x.dtype, copy=False)
        import torch

        key = (x.device, x.dtype)
        if key not in self._torch:
            self._torch[key] = (torch.as_tensor(self.mean, device=x.device, dtype=torch.float32),
                                torch.as_tensor(self.A, device=x.device, dtype=torch.float32))
        mean, A = self._torch[key]
        xf = x.float()
        return (xf - (xf - mean) @ A).to(x.dtype)


def _eraser_from_basis(whitener, mean, U):
    P = U @ U.T
    return Eraser(mean, whitener.W @ P @ whitener.W_pinv, U.shape[1])


def leace(moments, z, svd_tol=0.01, whitener=None):
    """Fit the LEACE eraser for concept z (G, k), one row per group.

    Columns of z are standardised first; directions of W Sigma_xz with singular
    value <= svd_tol are dropped (the reference package's default tolerance).
    """
    whitener = whitener or Whitener(moments.cov_xx())
    zs = moments.standardise_z(z)
    U, s, _ = np.linalg.svd(whitener.W @ moments.cov_xz(zs), full_matrices=False)
    return _eraser_from_basis(whitener, moments.mean_x, U[:, s > svd_tol])


def null_sampler(moments, whitener=None):
    """Square root of W B W: random whitened directions G = S g have covariance W B W."""
    whitener = whitener or Whitener(moments.cov_xx())
    evals, evecs = np.linalg.eigh(whitener.W @ moments.between_cov() @ whitener.W)
    return evecs * np.sqrt(np.clip(evals, 0, None))


def random_eraser(moments, rank, rng, whitener=None, sampler=None):
    """Erase a random rank-`rank` subspace drawn with covariance W B W (see module docstring)."""
    whitener = whitener or Whitener(moments.cov_xx())
    sampler = null_sampler(moments, whitener) if sampler is None else sampler
    rank = min(rank, whitener.rank, int((np.linalg.norm(sampler, axis=0) > 1e-9).sum()))
    U, _ = np.linalg.qr(sampler @ rng.standard_normal((sampler.shape[1], rank)))
    return _eraser_from_basis(whitener, moments.mean_x, U)


def quantile_edges(values, nbins, weights=None):
    """Interior edges of `nbins` equal-population bins (weighted by rows per group)."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=np.float64)
    cdf = np.cumsum(w[order]) / w.sum()
    idx = np.searchsorted(cdf, np.arange(1, nbins) / nbins)
    return np.unique(values[order][np.minimum(idx, len(values) - 1)])


def one_hot_bins(values, edges):
    b = np.searchsorted(edges, np.asarray(values), side="right")
    out = np.zeros((len(b), len(edges) + 1))
    out[np.arange(len(b)), b] = 1
    return out


def probe_score(x, target, categorical, max_rows=50000, seed=0):
    """Cross-validated linear-probe score for the concept on activations x.

    Categorical targets (1-D class labels): 2-fold logistic-regression accuracy,
    returned with the majority-class rate as chance. Continuous targets (N, k):
    2-fold ridge R^2 averaged over columns, chance 0.
    """
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))[:max_rows]
    x, target = np.asarray(x, dtype=np.float64)[idx], np.asarray(target)[idx]
    cv = KFold(2, shuffle=True, random_state=seed)
    if categorical:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
        score = cross_val_score(model, x, target, cv=cv, scoring="accuracy").mean()
        chance = np.bincount(target.astype(int)).max() / len(target)
        return float(score), float(chance)
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=(1e-2, 1, 100)))
    return float(cross_val_score(model, x, target, cv=cv, scoring="r2").mean()), 0.0

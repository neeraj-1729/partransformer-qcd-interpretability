import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import known_classifiers as kc  # noqa: E402


def test_scalar_order_is_the_wp3b_order():
    import concept_erasure as ce
    assert kc.SCALARS == ce.SCALARS


def test_val_split_is_stratified_and_fixed():
    y = np.repeat(np.arange(10), [100, 200, 300, 100, 100, 100, 100, 100, 100, 50])
    v = kc.val_split(y)
    for c in range(10):
        assert v[y == c].sum() == round(0.1 * (y == c).sum())
    assert np.array_equal(v, kc.val_split(y))


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    X = rng.normal(size=(n, 6)) + np.eye(10)[y][:, :6] * 3
    return X, y


def test_classifiers_learn_a_separable_toy_problem():
    X, y = _toy()
    va = kc.val_split(y)
    for name, fit in kc.FITS.items():
        kw = dict(max_epochs=20) if name == "mlp" else {}
        proba, info = fit(X[~va], y[~va], X[va], y[va], **kw)
        p = proba(X[va])
        assert p.shape == (va.sum(), 10) and np.allclose(p.sum(1), 1)
        acc = (p.argmax(1) == y[va]).mean()
        assert acc > 0.5, (name, acc)  # classes 6-9 are not separated, so the ceiling is ~0.7

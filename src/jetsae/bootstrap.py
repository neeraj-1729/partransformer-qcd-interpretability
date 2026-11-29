"""Paired bootstrap of classifier metrics over evaluation jets (WP3f-WP3h, PLAN.md section 5).

Resamples are given as a (B, N) count matrix (`irc.bootstrap_counts`), shared by
every classifier or input variant that is compared, so differences are paired.
Metrics are computed as weighted statistics with the counts as weights.
"""
import numpy as np


def weighted_accuracy(pred, labels, counts):
    """(B,) accuracy under each resample."""
    hit = (pred == labels).astype(np.float64)
    return counts @ hit / counts.sum(1)


def weighted_recall(pred, labels, counts, n_classes=10):
    """(B, C) per-class recall under each resample."""
    out = np.full((len(counts), n_classes), np.nan)
    hit = (pred == labels).astype(np.float64)
    for c in range(n_classes):
        sel = labels == c
        if sel.any():
            w = counts[:, sel]
            out[:, c] = w @ hit[sel] / w.sum(1)
    return out


def weighted_auc(score, positive, counts, chunk=100):
    """(B,) Mann-Whitney AUC of `score` for the boolean `positive` under each resample (ties count 1/2)."""
    order = np.argsort(score, kind="stable")
    s, pos = score[order], positive[order]
    # group equal scores so that ties count half
    start = np.r_[True, s[1:] != s[:-1]]
    gid = np.cumsum(start) - 1
    n_g = gid[-1] + 1
    out = np.empty(len(counts))
    for a in range(0, len(counts), chunk):
        w = counts[a:a + chunk][:, order].astype(np.float64)
        wn, wp = np.where(pos, 0, w), np.where(pos, w, 0)
        if n_g == len(s):  # no ties
            gn, gp = wn, wp
        else:
            gn = np.zeros((len(w), n_g))
            gp = np.zeros((len(w), n_g))
            np.add.at(gn.T, gid, wn.T)
            np.add.at(gp.T, gid, wp.T)
        below = np.cumsum(gn, 1) - gn  # negatives with a strictly lower score
        num = (gp * (below + 0.5 * gn)).sum(1)
        out[a:a + chunk] = num / (gp.sum(1) * gn.sum(1))
    return out


def weighted_macro_auc(prob, labels, counts, n_classes=10):
    """(B,) mean over present classes of the one-vs-rest AUC of prob[:, c]."""
    present = [c for c in range(n_classes) if (labels == c).any()]
    return np.mean([weighted_auc(prob[:, c], labels == c, counts) for c in present], axis=0)


def ci(draws, level=0.95):
    """Percentile interval of the bootstrap draws, (lo, hi) per column."""
    a = (1 - level) / 2
    return np.quantile(draws, a, axis=0), np.quantile(draws, 1 - a, axis=0)


def two_sided_p(delta_draws):
    """Paired-bootstrap two-sided p for a difference being 0: 2 x the smaller tail, (1 + #) / (B + 1), at most 1."""
    d = np.asarray(delta_draws)
    b = d.shape[0]
    tail = np.minimum((d <= 0).sum(0), (d >= 0).sum(0))
    p = np.minimum(1.0, 2 * (1 + tail) / (b + 1))
    return np.where(np.isnan(d).any(0), np.nan, p)  # NaN draws (e.g. an absent class): no test


def softmax(logits):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

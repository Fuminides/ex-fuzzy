"""
Supervised fuzzification via MDLP (Fayyad-Irani) entropy discretization.

For each feature, recursive minimal-description-length discretization places cut
points exactly where the class distribution changes, using the MDL stopping
criterion to decide how many cuts a feature deserves (0 for uninformative
features). The resulting cut points are turned into overlapping *trapezoidal*
fuzzy sets — same shape ex_fuzzy's quantile partitioner uses, so there is no
"Gaussian shape tax", but with supervised, class-aware boundaries.

Drop-in replacement for ``ex_fuzzy.utils.construct_partitions``:

    parts = learn_partitions_mdlp(X_train, y_train)
    clf = FERL(parts, ...)

Reference: Fayyad & Irani (1993), "Multi-interval discretization of
continuous-valued attributes for classification learning".
"""
from __future__ import annotations

import numpy as np

from . import fuzzy_sets as fs

_TERM_NAMES = ["low", "lowmed", "med", "medhigh", "high"]


def _term_name(k: int, K: int) -> str:
    if K == 1:
        return "all"
    if K <= len(_TERM_NAMES):
        idx = int(round(k * (len(_TERM_NAMES) - 1) / max(K - 1, 1)))
        return f"{_TERM_NAMES[idx]}_{k}"
    return f"term_{k}"


def _entropy_from_counts(counts: np.ndarray, total: int) -> float:
    """Entropy of a non-empty segment from its class counts."""
    nz = counts[counts > 0]
    p = nz / total
    return float(-np.sum(p * np.log2(p)))


def _entropy_rows(counts: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Row-wise entropy of a (m, C) count matrix with per-row totals n (m,)."""
    p = counts / n[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(counts > 0, p * np.log2(p), 0.0)
    return -terms.sum(axis=1)


def _encode_labels(y, n: int):
    """Class codes 0..C-1 (labels in sorted order) of the first ``n`` labels, and C."""
    classes, codes = np.unique(np.asarray(y)[:n], return_inverse=True)
    return codes, len(classes)


def _mdlp_cuts_from_codes(x: np.ndarray, codes: np.ndarray, n_classes: int) -> list[float]:
    """``mdlp_cuts`` for labels already encoded as ``codes`` (0..n_classes-1, aligned with ``x``)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    # prefix[i] = class counts of the first i samples in x order. Whole numbers in float64: every difference and
    # total below is exact, so each segment sees the counts the one-hot cumulative sum used to give it.
    prefix = np.zeros((len(xs) + 1, n_classes))
    prefix[np.arange(1, len(xs) + 1), codes[order]] = 1.0
    prefix = np.cumsum(prefix, axis=0)
    # A cut before sample i is allowed only between different feature values.
    allowed = np.flatnonzero(xs[1:] != xs[:-1]) + 1
    cuts: list[float] = []

    def recurse(lo: int, hi: int):
        m = hi - lo
        if m < 2:
            return
        total = prefix[hi] - prefix[lo]
        k = int(np.count_nonzero(total))
        if k < 2:
            return
        first, last = np.searchsorted(allowed, [lo + 1, hi])
        if first == last:
            return
        base_ent = _entropy_from_counts(total, m)

        # Candidate splits at the allowed positions only: left = samples lo..i-1, right = i..hi-1. A row's entropy
        # depends only on its own counts, so these equal the entries of the full (m - 1)-row computation.
        positions = allowed[first:last]
        left = prefix[positions] - prefix[lo]
        right = total - left
        nl = (positions - lo).astype(float)
        nr = m - nl
        el = _entropy_rows(left, nl)
        er = _entropy_rows(right, nr)
        gain = base_ent - (nl / m) * el - (nr / m) * er

        j = int(np.argmax(gain))                    # leftmost max over the allowed positions
        best_i = int(positions[j])

        k1 = int(np.count_nonzero(left[j]))
        k2 = int(np.count_nonzero(right[j]))
        delta = np.log2(3 ** k - 2) - (k * base_ent - k1 * el[j] - k2 * er[j])
        threshold = (np.log2(m - 1) + delta) / m
        if gain[j] <= threshold:
            return

        cuts.append((xs[best_i - 1] + xs[best_i]) / 2.0)
        recurse(lo, best_i)
        recurse(best_i, hi)

    recurse(0, len(xs))
    return sorted(cuts)


def mdlp_cuts(x: np.ndarray, y: np.ndarray) -> list[float]:
    """
    Return sorted MDLP cut points for one feature.

    Vectorized implementation: sort once, and at each recursion level evaluate
    *all* allowed candidate splits at once via prefix class counts (no Python
    loop). Typical cost O(N log N * C); the cut selection is identical to the
    naive O(N^2) version (validated to match exactly).
    """
    x = np.asarray(x, dtype=float)
    codes, n_classes = _encode_labels(y, len(x))
    return _mdlp_cuts_from_codes(x, codes, n_classes)


def cuts_to_trapezoids(cuts: list[float], lo: float, hi: float,
                       overlap_frac: float = 0.8) -> list:
    """
    Build overlapping trapezoidal fuzzy sets from cut points.

    Adjacent sets cross at 0.5 over each interior cut; the first/last sets are
    shouldered (full membership out to the feature min/max).
    """
    if hi - lo < 1e-9:
        hi = lo + 1e-6
    bounds = [lo] + list(cuts) + [hi]
    K = len(bounds) - 1

    sets = []
    for i in range(K):
        L, R = bounds[i], bounds[i + 1]
        # Symmetric half-overlap at each interior boundary (matched across the
        # shared cut so neighbors cross at 0.5).
        left_w = 0.0 if i == 0 else 0.5 * overlap_frac * min(bounds[i] - bounds[i - 1], R - L)
        right_w = 0.0 if i == K - 1 else 0.5 * overlap_frac * min(R - L, bounds[i + 2] - R)
        a, b, c, d = L - left_w, L + left_w, R - right_w, R + right_w
        if i == 0:
            a = b = lo
        if i == K - 1:
            c = d = hi
        # Keep monotone a <= b <= c <= d.
        b = min(b, c)
        a = min(a, b)
        d = max(d, c)
        sets.append(fs.FS(name=_term_name(i, K),
                          membership_parameters=[float(a), float(b), float(c), float(d)],
                          domain=[float(lo), float(hi)]))
    return sets


def learn_partitions_mdlp(X: np.ndarray, y: np.ndarray, overlap_frac: float = 0.8,
                          fallback_median: bool = True) -> list:
    """
    Supervised trapezoidal partitions via MDLP, as a list[fuzzyVariable].

    ``fallback_median`` controls uninformative features (MDLP returns no cut):
    if True they get a single median split (2 terms) so the feature stays
    usable by the tree; if False they get a single all-covering term.
    """
    X = np.asarray(X, dtype=float)
    variables = []
    if X.shape[1]:
        codes, n_classes = _encode_labels(y, len(X))      # the labels do not depend on the feature
    for j in range(X.shape[1]):
        col = X[:, j]
        lo, hi = float(col.min()), float(col.max())
        cuts = _mdlp_cuts_from_codes(col, codes, n_classes)
        if not cuts and fallback_median and hi > lo:
            cuts = [float(np.median(col))]
        sets = cuts_to_trapezoids(cuts, lo, hi, overlap_frac=overlap_frac)
        variables.append(fs.fuzzyVariable(name=f"feature_{j}", fuzzy_sets=sets))
    return variables


__all__ = ["cuts_to_trapezoids", "learn_partitions_mdlp", "mdlp_cuts"]

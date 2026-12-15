"""
Deep fuzzy evidential rule trees with learned soft splits (FERL-deep).

:class:`DeepFERL` is the high-accuracy member of the FERL family. :class:`FERL`
grows a compact tree over a fixed or learned partition under a rule budget.
DeepFERL instead grows a deep binary tree recursively. Each split sits at the
weighted-Gini optimal threshold for the samples reaching the node, drawn as a
linear soft ramp whose half-width is the bootstrap spread of that threshold: a
stable cut becomes nearly crisp and an unstable one stays fuzzy. Point
predictions are a soft vote over the leaves, and the evidential read-out uses
the same Dempster--Shafer combination rules as FERL.

The estimator is a port of ``LearnedFuzzyTree`` from the ``fuzzy_greedy_tree``
repository, the model its paper reports as FERL-deep. For the same data and
seed it grows the same tree and makes the same predictions with the default
Gini criterion. Its CCI criterion measures macro F1 where the original measures
accuracy.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from . import _evidence

EPS = 1e-9


def _best_cut(x, y_oh, w, parent, W, criterion="gini"):
    """
    Return ``(gain, threshold)`` for the best crisp cut on one feature.

    ``criterion='gini'`` maximizes the weighted-Gini impurity reduction.
    ``criterion='cci'`` maximizes the Complete Classification Index: the gain in
    the node's weighted macro F1 when its single majority class is replaced by
    its two children's majority classes, floored at 0, with a tiny Gini term to
    break ties. All candidate cuts are evaluated at once from cumulative class
    weights.
    """
    order = np.argsort(x, kind="mergesort")
    return _cut_sorted(x[order], y_oh[order], w[order], parent, W, criterion)


_macro_f1 = None                                                 # imported by the first "cci" gain


def _gains(l, r, Wl, Wr, tot, parent, W, criterion):
    """
    Gain of every candidate cut: ``l`` and ``r`` are the ``(m, C)`` class weights left and right of each cut,
    ``Wl`` and ``Wr`` their totals, ``tot`` the node's class weights (``(C,)``, or ``(m, C)`` when the candidates
    come from several nodes or features) and ``W`` its total weight. Every term is elementwise, so batching
    candidates from different features or resamples changes no value.
    """
    gini_l = 1.0 - ((l / Wl[:, None]) ** 2).sum(1)
    gini_r = 1.0 - ((r / Wr[:, None]) ** 2).sum(1)
    gini_gain = parent - (Wl / W * gini_l + Wr / W * gini_r)  # (m,)
    if criterion != "cci":
        return gini_gain
    global _macro_f1
    if _macro_f1 is None:                                        # only this criterion needs it (and what it loads)
        from ._fitness import _macro_f1
    classes = np.arange(l.shape[1])
    hit_l = l.argmax(1)[:, None] == classes                      # (m, C): each child's majority class
    hit_r = r.argmax(1)[:, None] == classes
    children = _macro_f1(l * hit_l + r * hit_r, Wl[:, None] * hit_l + Wr[:, None] * hit_r, tot)
    hit = classes == np.expand_dims(tot.argmax(-1), -1)
    before = _macro_f1(tot * hit, W * hit, tot)
    return np.clip(children - before, 0.0, None) + 1e-6 * np.clip(gini_gain, 0.0, None)


def _cut_sorted(xs, ys, ws, parent, W, criterion="gini"):
    """:func:`_best_cut` on a feature already in stable ascending order, with its class rows and weights."""
    cum = np.cumsum(ys * ws[:, None], axis=0)                 # (n, C)
    Wl_arr = np.cumsum(ws)                                    # (n,)
    tot = cum[-1]                                             # (C,)
    bnd = np.flatnonzero(xs[:-1] != xs[1:])                   # candidate split rows
    if bnd.size == 0:
        return 0.0, None
    Wl = Wl_arr[bnd]
    Wr = W - Wl
    ok = (Wl > EPS) & (Wr > EPS)
    if not ok.any():
        return 0.0, None
    bnd, Wl, Wr = bnd[ok], Wl[ok], Wr[ok]
    l = cum[bnd]                                              # (m, C)
    gain = _gains(l, tot[None, :] - l, Wl, Wr, tot, parent, W, criterion)
    k = int(np.argmax(gain))
    if gain[k] <= 0.0:
        return 0.0, None
    i = bnd[k]
    return float(gain[k]), 0.5 * (xs[i] + xs[i + 1])


def _search(XT, y_oh, w, orders, parent, W, criterion, budget=1 << 20):
    """
    ``(feature, gain, threshold)`` of the best cut over all features of a node, ``(-1, 0.0, None)`` if none gains.

    ``orders`` holds, per feature (row of ``XT``), the node's rows in stable ascending order. Equal to a loop of
    :func:`_cut_sorted` over the features that keeps a feature only when its gain is strictly greater: the
    cumulative sums run along the rows of each feature in the same order, the gains are the same elementwise
    expressions, and the first maximum of the feature-major, ascending-position candidate list is the first feature
    with the largest gain at its first candidate. Features go in chunks of at most ``budget`` class-weight entries.
    """
    n_features, n_eff = orders.shape
    n_classes = y_oh.shape[1]
    step = max(1, budget // (n_eff * n_classes))
    best, best_gain, best_threshold = -1, 0.0, None
    for first in range(0, n_features, step):
        G = orders[first:first + step]                            # (F, n_eff): row numbers per feature
        xs = np.take_along_axis(XT[first:first + step], G, axis=1)
        ws = w[G]
        cum = np.cumsum(y_oh[G] * ws[:, :, None], axis=1)         # (F, n_eff, C), sequential along the rows
        Wl_arr = np.cumsum(ws, axis=1)
        feature, pos = np.nonzero(xs[:, :-1] != xs[:, 1:])        # candidate cuts, feature-major, ascending
        Wl = Wl_arr[feature, pos]
        Wr = W - Wl
        ok = (Wl > EPS) & (Wr > EPS)
        if not ok.any():
            continue
        feature, pos, Wl, Wr = feature[ok], pos[ok], Wl[ok], Wr[ok]
        l = cum[feature, pos]
        tot = cum[feature, -1]
        gain = _gains(l, tot - l, Wl, Wr, tot, parent, W, criterion)
        k = int(np.argmax(gain))
        if gain[k] > 0.0 and gain[k] > best_gain:
            f, i = int(feature[k]), int(pos[k])
            best, best_gain, best_threshold = first + f, float(gain[k]), 0.5 * (xs[f, i] + xs[f, i + 1])
    return best, best_gain, best_threshold


def _feature_orders(XT):
    """
    Row numbers of every feature (row of ``XT``) in stable ascending order.

    Sorted once at the root and filtered down the tree: a stable sort of a subset is the sorted whole restricted
    to that subset (ties keep their row order), so every node sees the sequences it would have sorted itself.
    """
    orders = np.argsort(XT, axis=1, kind="mergesort")
    return orders.astype(np.int32) if XT.shape[1] < 2 ** 31 else orders


def _resamples(rng, pw, n_boot, budget=1 << 21):
    """
    Blocks of the ``n_boot`` bootstrap resamples drawn with probabilities ``pw``, as rows of sample indices.

    Equal to ``n_boot`` calls of ``rng.choice(len(pw), len(pw), p=pw)``, with the generator left in the same state:
    ``choice`` draws ``len(pw)`` uniforms and looks each up in the cumulative distribution, and ``random((k, n))``
    consumes the stream exactly as ``k`` calls of ``random(n)``. A block holds at most ``budget`` uniforms.
    """
    n_eff = len(pw)
    cdf = pw.cumsum()
    cdf /= cdf[-1]
    block = max(1, budget // n_eff)
    for first in range(0, n_boot, block):
        yield cdf.searchsorted(rng.random((min(block, n_boot - first), n_eff)), side="right")


def _bootstrap_thresholds(xs, codes, local, pw, rng, n_boot, n_classes, criterion, budget=1 << 22):
    """
    The cut ``_best_cut`` finds on each of ``n_boot`` bootstrap resamples with unit weights, replicates with no
    usable cut left out, in replicate order.

    ``xs`` is the node's chosen feature in stable ascending order, ``codes`` the class index of each of those rows
    and ``local`` the position of each among the node's rows by row number, which is what the draws index.
    A resample matters only through how often each row was drawn, so all replicates are histogrammed at once over
    ``(replicate, distinct value, class)``. The cumulative class counts are integers, exact in any order and equal
    to ``_best_cut``'s ``cum`` at the same cuts; a replicate's candidate cuts are its present values but the
    largest, in ascending order, so ``argmax`` keeps the same first maximum; the threshold joins the same two
    values. Replicates are processed in blocks of at most ``budget`` array elements.
    """
    n_eff = len(xs)
    new = np.ones(n_eff, dtype=bool)
    new[1:] = xs[1:] != xs[:-1]
    values = xs[new]
    n_values = len(values)
    cell = np.empty(n_eff, dtype=np.intp)                         # (distinct value, class) cell of each node row
    cell[local] = (np.cumsum(new) - 1) * n_classes + codes
    W = float(n_eff)
    per_replicate = 3 * n_eff + 12 * n_values * n_classes
    thetas = []
    for idx in _resamples(rng, pw, n_boot, budget=max(1, budget // per_replicate) * n_eff):
        k = len(idx)
        draws = cell[idx] + (np.arange(k) * (n_values * n_classes))[:, None]
        hist = np.bincount(draws.ravel(), minlength=k * n_values * n_classes).reshape(k, n_values, n_classes)
        cum = np.cumsum(hist.astype(float), axis=1)
        rep, pos = np.nonzero(hist.sum(2) > 0)                    # present values, replicate-major, ascending
        last = np.ones(len(rep), dtype=bool)                      # a replicate's largest value allows no cut
        last[:-1] = rep[1:] != rep[:-1]
        cand = np.flatnonzero(~last)
        if cand.size == 0:
            continue
        rep_c, pos_c = rep[cand], pos[cand]
        l = cum[rep_c, pos_c]
        tot = cum[rep_c, -1]
        Wl = l.sum(1)
        gain = _gains(l, tot - l, Wl, W - Wl, tot, 1.0, W, criterion)
        starts = np.flatnonzero(np.r_[True, rep_c[1:] != rep_c[:-1]])
        for begin, end in zip(starts, np.r_[starts[1:], len(rep_c)]):
            j = begin + int(np.argmax(gain[begin:end]))
            if gain[j] > 0.0:
                thetas.append(0.5 * (values[pos_c[j]] + values[pos[cand[j] + 1]]))
    return thetas


def _ramp(x, center, h):
    """Membership of the 'below' branch: 1 at ``center - h``, 0 at ``center + h``."""
    return np.clip((center + h - x) / (2.0 * h), 0.0, 1.0)


class DeepFERL(BaseEstimator, ClassifierMixin):
    """
    Deep FERL: a recursively grown fuzzy rule tree with learned soft splits.

    Args:
        max_depth (int, default=12):
            Maximum depth of the tree.
        min_leaf_w (float, default=2.0):
            Minimum fuzzy weight (sum of memberships) each child of a split must
            keep. Nodes with less than twice this weight become leaves.
        n_boot (int, default=25):
            Bootstrap replicates used to estimate each split's location and width
            when ``width="bootstrap"``.
        width ({"bootstrap"} or float, default="bootstrap"):
            ``"bootstrap"`` centers each ramp on the mean of the bootstrap
            thresholds, with half-width equal to their standard deviation. A
            positive float ``c`` centers the ramp on the optimal threshold, with
            half-width ``c`` times the node's weighted feature standard deviation.
        criterion ({"gini", "cci"}, default="gini"):
            Split criterion. Gini is the stronger choice once split locations are
            learned; CCI favors cuts that raise the node's macro F1.
        bounded_support (bool, default=True):
            Gate each split to the node's training range on its feature, widened on
            both sides by ``oob_margin`` times that range. Far out-of-distribution
            samples then reach no leaf and surface as ignorance; in-distribution
            predictions are unaffected.
        oob_margin (float, default=1.0):
            Relative margin of the bounded support gate.
        random_state (int, optional):
            Seed for the bootstrap resampling.

    Attributes:
        classes_ (np.ndarray):
            Class labels seen during ``fit``.
        n_features_in_ (int):
            Number of features seen during ``fit``.
        feature_names_in_ (np.ndarray):
            Feature names, when ``X`` was a DataFrame with string column names.
        root_ (dict):
            Root of the fitted tree. Internal nodes hold the split feature ``f``,
            ramp ``center`` and half-width ``h``, the node's training range
            ``lo``/``hi``, and children ``L`` (below) and ``R`` (above). Every node
            holds its Laplace-smoothed class distribution ``dist`` and fuzzy
            training ``support``.
        n_leaves_ (int):
            Number of leaves, which are the model's rules.
    """

    def __init__(self, max_depth: int = 12, min_leaf_w: float = 2.0, n_boot: int = 25,
                 width="bootstrap", criterion: str = "gini", bounded_support: bool = True,
                 oob_margin: float = 1.0, random_state=None):
        self.max_depth = max_depth
        self.min_leaf_w = min_leaf_w
        self.n_boot = n_boot
        self.width = width
        self.criterion = criterion
        self.bounded_support = bounded_support
        self.oob_margin = oob_margin
        self.random_state = random_state

    # ------------------------------------------------------------------ fitting
    def _validate_params(self):
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, (int, np.integer)) \
                or self.max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer.")
        if not self.min_leaf_w > 0:
            raise ValueError("min_leaf_w must be positive.")
        if self.criterion not in ("gini", "cci"):
            raise ValueError("criterion must be either 'gini' or 'cci'.")
        if isinstance(self.width, str):
            if self.width != "bootstrap":
                raise ValueError("width must be 'bootstrap' or a positive number.")
            if isinstance(self.n_boot, bool) or not isinstance(self.n_boot, (int, np.integer)) \
                    or self.n_boot < 2:
                raise ValueError("n_boot must be an integer of at least 2 when width='bootstrap'.")
        elif isinstance(self.width, bool) or not isinstance(self.width, (int, float, np.number)) \
                or not self.width > 0:
            raise ValueError("width must be 'bootstrap' or a positive number.")
        if not self.oob_margin >= 0:
            raise ValueError("oob_margin must be non-negative.")

    def fit(self, X, y):
        """
        Grow the tree.

        Args:
            X (array-like of shape (n_samples, n_features)):
                Training features. Must be finite.
            y (array-like of shape (n_samples,)):
                Class labels.

        Returns:
            DeepFERL
                The fitted estimator.
        """
        self._validate_params()
        if hasattr(X, "columns"):
            columns = np.asarray(X.columns, dtype=object)
            if all(isinstance(name, str) for name in columns):
                self.feature_names_in_ = columns
            elif hasattr(self, "feature_names_in_"):
                del self.feature_names_in_
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if y.ndim != 1:
            y = np.ravel(y)
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")
        if len(X) == 0:
            raise ValueError("DeepFERL requires at least one training sample.")
        if not np.all(np.isfinite(X)):
            raise ValueError("DeepFERL does not support NaN or infinite feature values.")

        self.classes_, y_index = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self._y_oh = np.eye(len(self.classes_))[y_index]
        self._y_idx = y_index
        self._XT = np.ascontiguousarray(X.T)                   # one contiguous row per feature
        self._rng = np.random.default_rng(self.random_state)
        # Full-length scratch vectors: zeros to sum a node's weights in the order of a full-length vector, the
        # weights of the node's rows for the cut search, and a mark of the node's rows to filter the orders.
        self._zeros, self._weights, self._mark = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X), dtype=bool)
        self.n_leaves_ = 0
        try:
            self.root_ = self._build((np.arange(len(X)), np.ones(len(X))), 0, _feature_orders(self._XT))
        finally:                                               # release training references
            self._XT = self._y_oh = self._y_idx = self._rng = None
            self._zeros = self._weights = self._mark = None
        return self

    def _total(self, rows, weights):
        """
        ``w.sum()`` of the full-length weight vector ``w`` that is ``weights`` at ``rows`` and zero elsewhere.

        A sum of the node's weights alone would add them in another order than the pairwise order over all
        samples; the weights are scattered into a vector of zeros the length of the training set and summed there
        (the zeros are exact), and the vector is cleared again.
        """
        zeros = self._zeros
        zeros[rows] = weights
        total = zeros.sum()
        zeros[rows] = 0.0
        return total

    def _class_sums(self, rows, weights):
        """
        ``(y_oh * w[:, None]).sum(0)`` for the full-length ``w`` that is ``weights`` at ``rows``: ``bincount`` adds the
        weights of each class one at a time in ascending row order, as the sum over the rows of the ``(n, C)``
        array does (rows of other classes and rows with zero weight add ``0.0``, which changes nothing).
        """
        return np.bincount(self._y_idx[rows], weights=weights, minlength=self._y_oh.shape[1])

    def _leaf(self, w, W, cls=None):
        """``w`` is ``(rows, weights)``, ``W`` its full-length sum and ``cls`` its class sums, when the caller has them."""
        self.n_leaves_ += 1
        if cls is None:
            cls = self._class_sums(*w)
        cnt = cls + 1.0                                        # Laplace
        return {"leaf": True, "dist": cnt / cnt.sum(), "support": float(W)}

    def _build(self, w, depth, orders, W=None):
        """
        Grow the node whose fuzzy weights are ``w = (rows, weights)``: the rows with nonzero weight, in ascending
        order, and their weights. Every other row has weight ``0.0`` and adds nothing to any sum taken in row order.
        """
        rows, wc = w
        if W is None:
            W = self._total(rows, wc)
        if depth >= self.max_depth or W < 2 * self.min_leaf_w:
            return self._leaf(w, W)
        cls = self._class_sums(rows, wc)                       # class sums, shared by p, the leaf and the node
        p = cls / W
        parent = 1.0 - (p ** 2).sum()
        if parent < 1e-9:
            return self._leaf(w, W, cls)
        region = wc > 1e-6
        n_eff = int(region.sum())
        if n_eff < 4:
            return self._leaf(w, W, cls)
        in_region, wr = rows[region], wc[region]
        yr = self._y_oh[in_region]
        Wr = wr.sum()
        pr = 1.0 - (((yr * wr[:, None]).sum(0) / Wr) ** 2).sum()
        # The region's rows per feature, still in stable ascending order (a child's region lies inside its parent's).
        if n_eff < orders.shape[1]:                            # else every row of the orders is in the region
            mark = self._mark
            mark[in_region] = True
            orders = orders[mark[orders]].reshape(len(orders), n_eff)
            mark[in_region] = False
        self._weights[in_region] = wr                          # the cut search reads the weights of the region's rows
        bf, _gain, bthr = _search(self._XT, self._y_oh, self._weights, orders, pr, Wr, self.criterion)  # best feature
        if bf < 0:
            return self._leaf(w, W, cls)
        g = orders[bf]
        xs = self._XT[bf][g]                                   # the chosen feature in ascending order
        if self.width == "bootstrap":
            thetas = _bootstrap_thresholds(xs, self._y_idx[g], np.searchsorted(in_region, g), wr / Wr,
                                           self._rng, self.n_boot, self._y_oh.shape[1], self.criterion)
            if len(thetas) < 2:
                return self._leaf(w, W, cls)
            center, h = float(np.mean(thetas)), float(np.std(thetas))
        else:
            xr = self._XT[bf][in_region]
            mean = (wr * xr).sum() / Wr
            std = float(np.sqrt((wr * (xr - mean) ** 2).sum() / Wr))
            center, h = bthr, float(self.width) * std
        h = max(h, 1e-3 * (float(xs[-1] - xs[0]) + EPS))
        ml = _ramp(self._XT[bf][rows], center, h)
        wl, wR = wc * ml, wc * (1.0 - ml)
        Wl, WR = self._total(rows, wl), self._total(rows, wR)  # the children's own full-length sums
        if Wl < self.min_leaf_w or WR < self.min_leaf_w:
            return self._leaf(w, W, cls)
        cnt = cls + 1.0                                        # internal-node consequent
        keep_l, keep_r = wl != 0.0, wR != 0.0                  # a child carries the rows with weight
        return {"leaf": False, "f": bf, "center": center, "h": h,
                "lo": float(xs[0]), "hi": float(xs[-1]),
                "dist": cnt / cnt.sum(), "support": float(W),
                "L": self._build((rows[keep_l], wl[keep_l]), depth + 1, orders, Wl),
                "R": self._build((rows[keep_r], wR[keep_r]), depth + 1, orders, WR)}

    # --------------------------------------------------------------- inference
    def _prepare(self, X, observed_mask):
        check_is_fitted(self, attributes=["classes_", "root_"])
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError("X must be a one- or two-dimensional array.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but DeepFERL was fitted with "
                f"{self.n_features_in_} features."
            )
        if observed_mask is not None:
            observed_mask = np.asarray(observed_mask, dtype=bool)
            if observed_mask.ndim == 1:
                observed_mask = observed_mask.reshape(1, -1)
            if observed_mask.shape != X.shape:
                raise ValueError("observed_mask must have the same shape as X.")
        return X, observed_mask

    def _split(self, node, X, observed):
        """
        Routing weights ``(below, above)`` of a node, gated to its support.

        A sample whose split feature is unobserved sends half of its weight
        down each branch, so leaf weights still sum to its total routing mass.
        """
        missing = None if observed is None else ~observed[:, node["f"]]
        return self._route(node, X[:, node["f"]], missing)

    def _route(self, node, xf, missing):
        """:meth:`_split` on the split feature's values ``xf`` and the mask ``missing`` of its unobserved cells."""
        ml = _ramp(xf, node["center"], node["h"])
        if self.bounded_support:
            lo, hi = node["lo"], node["hi"]
            g = self.oob_margin * (hi - lo) + EPS
            gate = np.clip((xf - (lo - g)) / g, 0.0, 1.0) * np.clip(((hi + g) - xf) / g, 0.0, 1.0)
            left, right = ml * gate, (1.0 - ml) * gate
        else:
            left, right = ml, 1.0 - ml
        if missing is not None and missing.any():
            left = np.where(missing, 0.5, left)
            right = np.where(missing, 0.5, right)
        return left, right

    def _descend(self, node, X, rows, m, observed, nan_rows):
        """
        ``(child, rows, m)`` of the two branches of an internal node, for the rows with ``m`` and their weights.

        Only rows with a nonzero path weight go on: a row with ``m == 0`` has weight ``0.0 * left == 0.0`` in
        every descendant (the routing weights are finite and non-negative), which adds nothing to a leaf's total.
        Rows with a NaN cell (``nan_rows``, unmasked NaN propagates through ``0.0 * nan``) are never dropped.
        """
        f = node["f"]
        left, right = self._route(node, X[rows, f], None if observed is None else ~observed[rows, f])
        for child, share in ((node["L"], m * left), (node["R"], m * right)):
            keep = share != 0.0
            if nan_rows is not None:
                keep |= nan_rows[rows]
            yield child, rows[keep], share[keep]

    @staticmethod
    def _nan_rows(X):
        nan_rows = np.isnan(X).any(axis=1)
        return nan_rows if nan_rows.any() else None

    def _accumulate(self, node, X, rows, m, out, observed, nan_rows):
        if node["leaf"]:
            out[rows] += m[:, None] * node["dist"]
            return
        for child, child_rows, child_m in self._descend(node, X, rows, m, observed, nan_rows):
            self._accumulate(child, X, child_rows, child_m, out, observed, nan_rows)

    def predict_proba(self, X, observed_mask=None) -> np.ndarray:
        """
        Class probabilities from the soft vote of the leaves.

        Samples that reach no leaf, such as far out-of-distribution inputs under
        ``bounded_support``, receive uniform probabilities.

        Args:
            X (array-like of shape (n_samples, n_features)):
                Samples to predict.
            observed_mask (array-like of bool, optional):
                Same shape as ``X``; ``False`` marks an unobserved feature value.

        Returns:
            np.ndarray
                Probabilities of shape (n_samples, n_classes).
        """
        X, observed = self._prepare(X, observed_mask)
        C = len(self.classes_)
        out = np.zeros((len(X), C))
        self._accumulate(self.root_, X, np.arange(len(X)), np.ones(len(X)), out, observed, self._nan_rows(X))
        s = out.sum(1)
        out[s <= EPS] = 1.0 / C
        return out / out.sum(1, keepdims=True)

    def predict(self, X, observed_mask=None) -> np.ndarray:
        """Predict the most probable class for each sample."""
        return self.classes_[self.predict_proba(X, observed_mask).argmax(1)]

    def to_rule_classifier(self, feature_names: list = None):
        """
        The fitted model as an exact additive rule base (``ex_fuzzy.rule_import.RuleBasedClassifier``).

        Every leaf is a rule weighted by its class distribution; see
        :func:`ex_fuzzy.rule_import.import_deep_ferl`.
        """
        from .rule_import import import_deep_ferl
        return import_deep_ferl(self, feature_names=feature_names)

    def _collect(self, node, X, rows, m, name, acc, observed, nan_rows, leaves_only=False):
        if name != "r" and (node["leaf"] or not leaves_only):
            full = np.zeros(len(X))                              # rows that stopped have weight 0.0 from here down
            full[rows] = m
            acc.append((name, full, node["dist"], node["support"]))
        if not node["leaf"]:                                     # leaves only: still descend through the others
            for suffix, (child, child_rows, child_m) in zip(
                    ("_0", "_1"), self._descend(node, X, rows, m, observed, nan_rows)):
                self._collect(child, X, child_rows, child_m, name + suffix, acc, observed, nan_rows, leaves_only)

    def node_activation_matrix(self, X, observed_mask=None):
        """
        Path membership of every non-root node.

        Returns:
            tuple
                ``(M, cons, names, support)``: firing of shape (n_samples, n_nodes),
                consequents of shape (n_nodes, n_classes), hierarchical node names
                (a child extends its parent's name with ``"_0"`` or ``"_1"``), and
                each node's fuzzy training support.
        """
        return self._node_activation(X, observed_mask, leaves_only=False)

    def _node_activation(self, X, observed_mask, leaves_only):
        """
        :meth:`node_activation_matrix`, of the leaves alone when ``leaves_only``.

        The leaves' firing is laid out column by column (Fortran order), as picking the leaf columns out of the
        full matrix returns it, so what is computed from it reduces its rows in the same order.
        """
        X, observed = self._prepare(X, observed_mask)
        acc = []
        self._collect(self.root_, X, np.arange(len(X)), np.ones(len(X)), "r", acc, observed, self._nan_rows(X),
                      leaves_only)
        if not acc:
            return (np.zeros((len(X), 0)), np.zeros((0, len(self.classes_))), [],
                    np.zeros(0))
        names = [entry[0] for entry in acc]
        if leaves_only:
            M = np.empty((len(X), len(acc)), order="F")
            for column, entry in enumerate(acc):
                M[:, column] = entry[1]
        else:
            M = np.stack([entry[1] for entry in acc], axis=1)
        cons = np.stack([entry[2] for entry in acc], axis=0)
        support = np.array([entry[3] for entry in acc], float)
        return M, cons, names, support

    @staticmethod
    def leaf_mask(names) -> np.ndarray:
        """Boolean mask of the nodes in ``names`` that have no descendant."""
        return _evidence.leaf_mask(names)

    @staticmethod
    def node_depths(names) -> np.ndarray:
        """Number of splits on the path to each node in ``names``."""
        return np.array([n.count("_") for n in names], float)

    def firing_strength(self, X, observed_mask=None) -> np.ndarray:
        """
        Total leaf firing per sample.

        In-distribution samples route all of their weight to the leaves (total
        1). Under ``bounded_support`` the total falls toward 0 outside the
        training range, which makes it an out-of-distribution signal.
        """
        M, _, names, _ = self.node_activation_matrix(X, observed_mask)
        if M.shape[1] == 0:
            return np.ones(M.shape[0])
        return M[:, self.leaf_mask(names)].sum(1)

    def predict_ds(self, X, observed_mask=None, leaves_only: bool = False, rule: str = "dempster",
                   top_p: float = None, reliability_vec=None, beta: float = 10.0):
        """
        Combine activated rule nodes as Dempster--Shafer evidence.

        Args:
            X (array-like of shape (n_samples, n_features)):
                Samples to predict.
            observed_mask (array-like of bool, optional):
                Same shape as ``X``; ``False`` marks an unobserved feature value.
            leaves_only (bool, default=False):
                Combine leaf rules only.
            rule (str, default="dempster"):
                One of ``"dempster"``, ``"cautious"``, ``"hybrid"``,
                ``"incremental"``, ``"incremental_local"`` or ``"mixture"``.
            top_p (float, optional):
                Top-p routing threshold applied to each consequent.
            reliability_vec (array-like, optional):
                Per-node reliability in [0, 1], aligned with the combined nodes,
                that discounts firing toward ignorance.
            beta (float, default=10.0):
                Support pseudo-count for the incremental and mixture reliabilities.

        Returns:
            tuple
                ``(betp, belief, plausibility, ignorance)``; the first three have
                shape (n_samples, n_classes) and ignorance has shape (n_samples,).
        """
        _evidence.check_rule(rule)
        M, cons, names, support = self._node_activation(X, observed_mask, leaves_only)
        if M.shape[1] > 0:
            if top_p is not None:
                M, cons = _evidence.route_top_p(M, cons, top_p)
            if reliability_vec is not None:
                M = M * np.clip(np.asarray(reliability_vec, float), 0.0, 1.0)[None, :]
        betp, belief, plausibility, ignorance, _ = _evidence.combine_evidence(
            M, cons, names, len(self.classes_), rule=rule, support=support, beta=beta)
        return betp, belief, plausibility, ignorance

    def predict_credal(self, X, observed_mask=None, leaves_only: bool = True,
                       rule: str = "dempster", **kwargs):
        """
        Pignistic probabilities, belief, plausibility and ignorance.

        Leaves are combined by default, which avoids repeating the evidence of
        nested internal rules on a deep tree.
        """
        return self.predict_ds(X, observed_mask=observed_mask, leaves_only=leaves_only,
                               rule=rule, **kwargs)

    def predict_set(self, X, observed_mask=None, leaves_only: bool = True,
                    rule: str = "dempster", **kwargs) -> np.ndarray:
        """
        Native credal prediction sets as a boolean class mask.

        A class is kept when its plausibility reaches the largest belief. A
        singleton is a confident prediction; a larger set abstains between its
        classes.
        """
        _, belief, plausibility, _ = self.predict_credal(
            X, observed_mask=observed_mask, leaves_only=leaves_only, rule=rule, **kwargs)
        return plausibility >= belief.max(axis=1, keepdims=True) - 1e-12

    def predict_dirichlet(self, X, observed_mask=None, u_floor: float = 1e-3, **ds_kwargs):
        """
        Dirichlet parameters ``alpha_c = K * Bel(c) / m(Theta) + 1`` per sample.

        ``u_floor`` keeps ignorance away from zero so confident samples give a
        finite concentration. Extra keyword arguments go to :meth:`predict_ds`.
        """
        _, belief, _, ignorance = self.predict_ds(X, observed_mask=observed_mask, **ds_kwargs)
        u = np.clip(ignorance, u_floor, 1.0)
        return len(self.classes_) * belief / u[:, None] + 1.0

    # ------------------------------------------------------------- inspection
    def n_rules(self) -> int:
        """Number of rules, i.e. leaves."""
        check_is_fitted(self, attributes=["root_"])
        return int(self.n_leaves_)

    def get_tree_stats(self) -> dict:
        """Structural statistics: leaves, internal nodes and leaf depths."""
        check_is_fitted(self, attributes=["root_"])
        leaf_depths, internal = [], 0
        stack = [(self.root_, 0)]
        while stack:
            node, depth = stack.pop()
            if node["leaf"]:
                leaf_depths.append(depth)
            else:
                internal += 1
                stack.append((node["R"], depth + 1))
                stack.append((node["L"], depth + 1))
        return {"leaves": len(leaf_depths), "internal_nodes": internal,
                "max_depth": int(max(leaf_depths)), "mean_leaf_depth": float(np.mean(leaf_depths)),
                "total_leaf_depth": int(sum(leaf_depths))}

    def print_tree(self, feature_names=None, decimals: int = 3) -> None:
        """
        Print the tree as soft threshold rules.

        Each split reads "feature is below/above center (± half-width)", and
        each leaf shows its most probable class, that probability and its
        support.
        """
        check_is_fitted(self, attributes=["root_"])
        if feature_names is None:
            feature_names = getattr(self, "feature_names_in_", None)
        if feature_names is None:
            feature_names = [f"x{index}" for index in range(self.n_features_in_)]

        def describe(node):
            best = int(np.argmax(node["dist"]))
            return (f"{self.classes_[best]} (p={node['dist'][best]:.{decimals}f}, "
                    f"support={node['support']:.1f})")

        print(f"root: {describe(self.root_)}")

        def walk(node, prefix):
            if node["leaf"]:
                return
            name = feature_names[node["f"]]
            spread = f"{node['center']:.{decimals}g} (±{node['h']:.{decimals}g})"
            for index, (branch, word) in enumerate(((node["L"], "below"), (node["R"], "above"))):
                last = index == 1
                marker = "└── " if last else "├── "
                label = "leaf: " + describe(branch) if branch["leaf"] else describe(branch)
                print(f"{prefix}{marker}{name} {word} {spread} -> {label}")
                walk(branch, prefix + ("    " if last else "│   "))

        walk(self.root_, "")

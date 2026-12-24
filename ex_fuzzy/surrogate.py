"""
Rule surrogates of any classifier: an Ex-Fuzzy rule model trained to imitate a fitted black box.

:func:`fit_rule_surrogate` labels data with the black box and fits a rule learner to those labels. The learner
is any estimator whose fitted model :func:`ex_fuzzy.rule_import.as_rule_classifier` accepts (FERL, DeepFERL,
Mine+Search, the genetic classifier, a scikit-learn tree, ...), so the surrogate is always a
:class:`ex_fuzzy.rule_import.RuleBasedClassifier` and every function of :mod:`ex_fuzzy.rule_protocol` applies to it.

Imitating the black box only on the training rows teaches the surrogate little about its behaviour between
them. As in model compression (Bucila, Caruana and Niculescu-Mizil, 2006, the MUNGE procedure) and in
TREPAN (Craven and Shavlik, 1996), the data can be enlarged with synthetic rows near the real ones, which the
black box labels too (``augment``):

- ``'munge'``: for every row, its nearest neighbour (standardised Euclidean distance on the continuous
  features, mismatches on the categorical ones); with probability ``swap_probability`` each feature is
  exchanged between the two, a continuous value drawn from a normal centred on the neighbour's with scale
  ``|a - b| / spread``. Continuous values stay within the range observed.
- ``'gaussian'``: every continuous feature moved by a normal of scale ``spread`` times its standard deviation;
  categorical features kept.
- None: the real rows only.

The labels are the black box's predictions (``labels='predict'``), or labels drawn from its class
probabilities (``labels='sample'``), which keep how sure it is in the share of each label near a row.

The real rows are split before anything is fitted: the surrogate never sees a ``holdout`` share of them, and
its fidelity (:func:`ex_fuzzy.rule_import.surrogate_fidelity`) is measured on the rows it was fitted on, on
those held out, and on fresh synthetic rows made from the fitted rows (off the data, where an augmented
surrogate should do better than one fitted on the rows alone). Fidelity says how well the rules describe the
black box, not how well either predicts the true labels.

Everything needed to audit or redo the surrogate is kept in ``surrogate_record_``, a dict of plain values:
the black box and learner (with its parameters), the data (shape and a SHA-256 of the rows), the augmentation,
the seed, the sizes of each part, the fidelity on each and the size of the rule base.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np

from . import rule_import

AUGMENTATIONS = ('munge', 'gaussian', None)
LABELS = ('predict', 'sample')


def _as_array(X) -> np.ndarray:
    return np.asarray(getattr(X, 'values', X), dtype=float)


def _categorical_mask(n_features: int, categorical) -> np.ndarray:
    mask = np.zeros(n_features, dtype=bool)
    if categorical is not None:
        indexes = np.asarray(list(categorical), dtype=int)
        if indexes.size and (indexes.min() < 0 or indexes.max() >= n_features):
            raise ValueError(f'categorical holds a column outside 0..{n_features - 1}.')
        mask[indexes] = True
    return mask


def munge(X, n_samples: int, swap_probability: float = 0.5, spread: float = 1.0, categorical=None,
          random_state=None) -> np.ndarray:
    """
    ``n_samples`` synthetic rows near the rows of ``X`` by the MUNGE procedure (Bucila et al., 2006).

    Rounds go over the rows in a random order until there are enough: each row and its nearest neighbour
    exchange every feature with probability ``swap_probability``; a continuous feature is drawn from a normal
    centred on the other row's value, with standard deviation ``|a - b| / spread``, and kept within the range
    observed in ``X``; a categorical one (``categorical``: column indexes) is swapped as it is. Each pair gives
    two rows.

    Args:
        X: the real rows (samples x features).
        n_samples: number of synthetic rows.
        swap_probability: chance that a feature is exchanged.
        spread: the larger, the closer the drawn values stay to the neighbour's.
        categorical: indexes of the columns that are categories (integer codes).
        random_state: seed.

    Raises:
        ValueError: with fewer than two rows or bad arguments.
    """
    X = _as_array(X)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError('munge needs at least two rows.')
    if not 0.0 <= swap_probability <= 1.0:
        raise ValueError(f'swap_probability must be in [0, 1], got {swap_probability}.')
    if spread <= 0:
        raise ValueError(f'spread must be positive, got {spread}.')
    if n_samples < 0:
        raise ValueError(f'n_samples must be at least 0, got {n_samples}.')
    rng = np.random.default_rng(random_state)
    categorical = _categorical_mask(X.shape[1], categorical)
    continuous = ~categorical
    low, high = X.min(axis=0), X.max(axis=0)
    scale = X[:, continuous].std(axis=0)
    scale[scale == 0] = 1.0
    Z = X[:, continuous] / scale
    neighbours = np.empty(len(X), dtype=int)
    for start in range(0, len(X), 512):  # nearest neighbour of every row, in blocks
        block = slice(start, min(start + 512, len(X)))
        distance = ((Z[block, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
        if categorical.any():
            distance += (X[block, None, :][..., categorical] != X[None, :, :][..., categorical]).sum(axis=2)
        distance[np.arange(distance.shape[0]), np.arange(block.start, block.stop)] = np.inf
        neighbours[block] = distance.argmin(axis=1)
    out = []
    made = 0
    while made < n_samples:
        for index in rng.permutation(len(X)):
            a, b = X[index].copy(), X[neighbours[index]].copy()
            swap = rng.random(X.shape[1]) < swap_probability
            width = np.abs(a - b) / spread
            new_a, new_b = a.copy(), b.copy()
            both = swap & continuous
            new_a[both] = rng.normal(b[both], width[both])
            new_b[both] = rng.normal(a[both], width[both])
            exchanged = swap & categorical
            new_a[exchanged], new_b[exchanged] = b[exchanged], a[exchanged]
            out += [new_a, new_b]
            made += 2
            if made >= n_samples:
                break
    synthetic = np.array(out[:n_samples]).reshape(n_samples, X.shape[1])
    return np.clip(synthetic, low, high)


def gaussian_noise(X, n_samples: int, spread: float = 0.1, categorical=None, random_state=None) -> np.ndarray:
    """``n_samples`` rows of ``X`` (drawn with replacement) with every continuous feature moved by a normal of
    standard deviation ``spread`` times its own; categorical columns and the observed range are kept."""
    X = _as_array(X)
    if spread < 0:
        raise ValueError(f'spread must be at least 0, got {spread}.')
    rng = np.random.default_rng(random_state)
    continuous = ~_categorical_mask(X.shape[1], categorical)
    rows = X[rng.integers(0, len(X), n_samples)].copy()
    rows[:, continuous] += rng.normal(size=(n_samples, int(continuous.sum()))) * spread * X[:, continuous].std(axis=0)
    return np.clip(rows, X.min(axis=0), X.max(axis=0))


def _synthetic(X, n_samples, augment, swap_probability, spread, categorical, random_state) -> np.ndarray:
    if augment is None or n_samples == 0:
        return np.empty((0, X.shape[1]))
    if augment == 'munge':
        return munge(X, n_samples, swap_probability, spread, categorical, random_state)
    return gaussian_noise(X, n_samples, spread, categorical, random_state)


def _labels_of(black_box, X, labels, rng) -> np.ndarray:
    if labels == 'predict' or not hasattr(black_box, 'predict_proba'):
        return np.asarray(black_box.predict(X))
    proba = np.asarray(black_box.predict_proba(X), dtype=float)
    classes = np.asarray(getattr(black_box, 'classes_', np.arange(proba.shape[1])))
    cumulative = proba.cumsum(axis=1)
    draws = rng.random(len(X))[:, None]
    return classes[np.minimum((draws > cumulative).sum(axis=1), len(classes) - 1)]


def _plain_params(estimator) -> dict:
    params = {}
    for key, value in (estimator.get_params(deep=False).items() if hasattr(estimator, 'get_params') else []):
        params[key] = value if isinstance(value, (bool, int, float, str, type(None))) else repr(value)
    return params


def fit_rule_surrogate(black_box, X, learner=None, augment: Optional[str] = 'munge', n_synthetic: int = None,
                       labels: str = 'predict', holdout: float = 0.25, swap_probability: float = 0.5,
                       spread: float = None, categorical=None, n_check: int = None,
                       random_state=None) -> rule_import.RuleBasedClassifier:
    """
    Fits a rule model that imitates a fitted classifier, and records how it was made and how well it follows.

    Args:
        black_box: the fitted classifier to explain (``predict``; ``predict_proba`` for ``labels='sample'``).
        X: real rows (unlabelled is fine); the black box labels them.
        learner: an unfitted estimator whose fitted model ``as_rule_classifier`` accepts; ``FERL()`` by default.
        augment: ``'munge'`` (default), ``'gaussian'`` or None (see the module docstring).
        n_synthetic: synthetic rows added to the fitted rows; twice their number by default (0 with
            ``augment=None``).
        labels: ``'predict'`` (the black box's labels) or ``'sample'`` (drawn from its probabilities).
        holdout: share of the real rows kept out of the fit to measure fidelity; 0 keeps none.
        swap_probability: MUNGE's chance of exchanging a feature.
        spread: MUNGE's spread (1.0 by default) or the Gaussian scale (0.1 by default).
        categorical: indexes of the columns that are categories.
        n_check: fresh synthetic rows on which fidelity off the data is measured; as many as the fitted rows by
            default, at most 10,000 (none with ``augment=None``).
        random_state: seed of the split, the synthetic rows, the sampled labels and, if it has none, the learner.

    Returns:
        the surrogate, a :class:`ex_fuzzy.rule_import.RuleBasedClassifier`, with ``fidelity_`` (a dict per
        part: ``fit``, ``holdout``, ``synthetic``, each :func:`ex_fuzzy.rule_import.surrogate_fidelity`),
        ``learner_`` (the fitted learner) and ``surrogate_record_`` (plain values, see the module docstring).

    Raises:
        ValueError: for bad arguments, or too few rows.
    """
    from sklearn.base import clone

    if augment not in AUGMENTATIONS:
        raise ValueError(f'augment must be one of {AUGMENTATIONS}, got {augment!r}.')
    if labels not in LABELS:
        raise ValueError(f'labels must be one of {LABELS}, got {labels!r}.')
    if not 0.0 <= holdout < 1.0:
        raise ValueError(f'holdout must be in [0, 1), got {holdout}.')
    X_all = _as_array(X)
    if X_all.ndim != 2 or len(X_all) < 4:
        raise ValueError('fit_rule_surrogate needs at least four rows.')
    if spread is None:
        spread = 1.0 if augment == 'munge' else 0.1
    rng = np.random.default_rng(random_state)
    seeds = rng.integers(0, 2 ** 31 - 1, size=4)

    order = rng.permutation(len(X_all))
    n_holdout = int(round(holdout * len(X_all)))
    X_fit, X_holdout = X_all[np.sort(order[n_holdout:])], X_all[np.sort(order[:n_holdout])]
    if n_synthetic is None:
        n_synthetic = 0 if augment is None else 2 * len(X_fit)
    if n_check is None:
        n_check = 0 if augment is None else min(len(X_fit), 10_000)
    synthetic = _synthetic(X_fit, int(n_synthetic), augment, swap_probability, spread, categorical, seeds[0])
    X_train = np.vstack([X_fit, synthetic])
    y_train = _labels_of(black_box, X_train, labels, np.random.default_rng(seeds[1]))

    if learner is None:
        from .ferl import FERL
        learner = FERL()
    learner = clone(learner)
    if 'random_state' in learner.get_params(deep=False) and learner.get_params(deep=False)['random_state'] is None:
        learner.set_params(random_state=int(seeds[2]))
    learner.fit(X_train, y_train)
    surrogate = rule_import.as_rule_classifier(learner)

    fidelity = dict(fit=rule_import.surrogate_fidelity(surrogate, black_box, X_fit))
    if len(X_holdout):
        fidelity['holdout'] = rule_import.surrogate_fidelity(surrogate, black_box, X_holdout)
    if n_check and augment is not None:
        check = _synthetic(X_fit, int(n_check), augment, swap_probability, spread, categorical, seeds[3])
        fidelity['synthetic'] = rule_import.surrogate_fidelity(surrogate, black_box, check)

    from . import __version__ as version
    surrogate.fidelity_ = fidelity
    surrogate.learner_ = learner
    surrogate.surrogate_record_ = dict(
        black_box=type(black_box).__module__ + '.' + type(black_box).__qualname__,
        learner=type(learner).__module__ + '.' + type(learner).__qualname__, learner_params=_plain_params(learner),
        data=dict(n_rows=int(len(X_all)), n_features=int(X_all.shape[1]),
                  sha256=hashlib.sha256(np.ascontiguousarray(X_all).tobytes()).hexdigest()),
        augment=augment, labels=labels, swap_probability=float(swap_probability), spread=float(spread),
        categorical=None if categorical is None else [int(c) for c in categorical],
        random_state=None if random_state is None else int(random_state),
        n_fit=int(len(X_fit)), n_holdout=int(len(X_holdout)), n_synthetic=int(len(synthetic)),
        n_check=int(n_check if augment is not None else 0),
        fidelity=fidelity, size={key: float(value) if isinstance(value, float) else int(value)
                                 for key, value in surrogate.complexity().items()},
        ex_fuzzy_version=str(version))
    return surrogate

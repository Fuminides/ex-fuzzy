"""
Class probabilities from rule beliefs, with two fitted weights.

A rule classifier believes in each class to some degree: the largest association degree of its rules for
that class (the genetic learner and imported rule bases) or the sum of its rule scores (Mine+Search).
Dividing those beliefs by their sum gives probabilities that are exactly 0 for every class without a firing
rule, so a single confident mistake makes the log-loss infinite (on noisy multiclass data it reached 12 to 14
nats per sample).

Here the probabilities are ``softmax(share_weight * share + strength_weight * beliefs)``, where ``share`` is
the beliefs divided by their sum. The share says how a sample's belief is split among the classes; the
beliefs themselves say how strongly the rules fire. Both weights are non-negative and both terms grow with
the belief, so the class with the largest belief stays the most probable and the predicted class does not
change. With only the strength term this is temperature scaling (Guo et al., 2017) on the beliefs,
``T = 1 / strength_weight``. That alone was worse than the plain division on easy data (iris), where weak
firing does not signal doubt; the share term recovers that case. A sample that fires no rule keeps the class
priors.

The weights are fitted by minimising the log-loss on labelled data. The loss is convex in them and the
beliefs are already computed, so the fit costs far less than one inference pass. Fitting on the training
data gave nearly the same log-loss on test data as fitting on the test data itself, for the genetic learner
and Mine+Search on six data sets. The targets get a Laplace correction (one pseudo-sample per class, spread
evenly). With it, training data the rules separate perfectly yields finite weights and probabilities below
1, instead of a model that is certain of everything it has seen.
"""
from __future__ import annotations

import numpy as np

#: Upper bound of each weight in the fit.
_MAX_WEIGHT = 1e4


def _covered(beliefs: np.ndarray) -> np.ndarray:
    return beliefs.sum(axis=1) > 0


def _shares(beliefs: np.ndarray, covered: np.ndarray) -> np.ndarray:
    totals = beliefs.sum(axis=1, keepdims=True)
    return np.divide(beliefs, totals, out=np.zeros_like(beliefs), where=covered[:, None])


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(logits)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def belief_probabilities(beliefs, priors=None, weights=None) -> np.ndarray:
    """
    Class probabilities from rule beliefs.

    Args:
        beliefs: ``(n_samples, n_classes)`` non-negative beliefs.
        priors: class distribution of samples whose beliefs are all 0; uniform when None.
        weights: ``(share_weight, strength_weight)`` of ``softmax(share_weight * share + strength_weight *
            beliefs)``. None keeps the plain division ``beliefs / beliefs.sum()``, which models fitted
            before the weights existed use.

    Returns:
        ``(n_samples, n_classes)`` rows that add up to 1.
    """
    beliefs = np.asarray(beliefs, dtype=float)
    n_classes = beliefs.shape[1]
    fallback = np.full(n_classes, 1.0 / n_classes) if priors is None else np.asarray(priors, dtype=float)
    covered = _covered(beliefs)
    shares = _shares(beliefs, covered)
    if weights is None:
        out = shares
    else:
        share_weight, strength_weight = (float(weight) for weight in weights)
        out = _softmax(share_weight * shares + strength_weight * beliefs)
    out[~covered] = fallback
    return out


def fit_belief_weights(beliefs, y) -> tuple:
    """
    The weights ``(share_weight, strength_weight)`` that minimise the log-loss of
    :func:`belief_probabilities` on the samples that fire some rule, against Laplace-corrected targets.

    Args:
        beliefs: ``(n_samples, n_classes)`` non-negative beliefs.
        y: class index of each sample, in ``0 .. n_classes - 1``.

    Returns:
        two non-negative floats; ``(1.0, 0.0)`` when no sample fires a rule (the weights are then unused).
    """
    from scipy.optimize import minimize

    beliefs = np.asarray(beliefs, dtype=float)
    y = np.asarray(y)
    if y.shape != (beliefs.shape[0],):
        raise ValueError(f'y has shape {y.shape}; expected ({beliefs.shape[0]},).')
    covered = _covered(beliefs)
    beliefs, y = beliefs[covered], y[covered].astype(int)
    n_samples, n_classes = beliefs.shape
    if n_samples == 0:
        return 1.0, 0.0
    if y.min() < 0 or y.max() >= n_classes:
        raise ValueError(f'y must hold class indexes 0 .. {n_classes - 1}.')
    # Laplace correction: each sample keeps 1 - smoothing of its class; one extra sample per class is spread.
    smoothing = n_classes / (n_samples + n_classes)
    targets = np.full((n_samples, n_classes), smoothing / n_classes)
    targets[np.arange(n_samples), y] += 1.0 - smoothing
    features = np.stack([_shares(beliefs, np.ones(n_samples, dtype=bool)), beliefs])  # (2, samples, classes)

    def loss(weights):
        logits = np.tensordot(weights, features, axes=1)
        top = logits.max(axis=1, keepdims=True)
        exponentials = np.exp(logits - top)
        sums = exponentials.sum(axis=1, keepdims=True)
        value = np.mean(top[:, 0] + np.log(sums[:, 0]) - np.sum(targets * logits, axis=1))
        residual = exponentials / sums - targets
        return value, np.einsum('fsc,sc->f', features, residual) / n_samples

    result = minimize(loss, np.ones(2), jac=True, method='L-BFGS-B', bounds=[(0.0, _MAX_WEIGHT)] * 2,
                      options={'ftol': 1e-12, 'gtol': 1e-9})
    return float(result.x[0]), float(result.x[1])

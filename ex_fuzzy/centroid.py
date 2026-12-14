# -*- coding: utf-8 -*-
"""
This is the source file that contains functions to compute centroids for the case of IV fuzzy sets,
which are commonly used when using the IV-T2 fuzzy sets.
"""
import numpy as np


def center_of_masses(z: np.array, w: np.array) -> np.array:
    """
    Computes the ponderated centroid with normalized weighting.

    Args:
        z: Vector of the referencial values.
        w: Vector of the fuzzy memberships.

    Returns:
        The ponderated sum.
    """
    return z @ w / np.sum(w)


def compute_centroid_t2_l(z: np.array, memberships: np.array) -> float:
    """
    Computes the left component of the centroid of an IV fuzzy set: the minimum, over every choice of a membership
    in [lower, upper] at each point, of the centre of masses (Karnik and Mendel, evaluating every switch point
    instead of iterating).

    Args:
        z: Vector of the referencial values.
        memberships: N x 2 matrix of the lower and upper memberships.

    Returns:
        The left end point of the centroid. NaN if every membership is zero.
    """
    if np.sum(np.mean(memberships, axis=1)) == 0:
        return np.nan

    return _switch_point_bound(z, memberships[:, 0], memberships[:, 1], False)


def compute_centroid_t2_r(z: np.array, memberships: np.array) -> float:
    """
    Computes the right component of the centroid of an IV fuzzy set: the maximum, over every choice of a membership
    in [lower, upper] at each point, of the centre of masses (Karnik and Mendel, evaluating every switch point
    instead of iterating).

    Args:
        z: Vector of the referencial values.
        memberships: N x 2 matrix of the lower and upper memberships.

    Returns:
        The right end point of the centroid. NaN if every membership is zero.
    """
    if np.sum(np.mean(memberships, axis=1)) == 0:
        return np.nan

    return _switch_point_bound(z, memberships[:, 0], memberships[:, 1], True)


def _switch_point_bound(centroids: np.array, lower: np.array, upper: np.array, right: bool) -> float:
    """
    Exact end point of the interval of weighted means of the centroids when each rule weight can take any value
    in [lower, upper].

    The weighted mean is a linear-fractional function of the weights, so its maximum (right end point) and its
    minimum (left end point) over the box are at a corner, and with the centroids sorted the corner is a switch
    point: the right end point uses the lower weights up to the switch and the upper ones after it, the left end
    point the reverse. Every switch point is evaluated with cumulative sums: no iteration.

    Args:
        centroids: M sized vector of referencial values (in any order).
        lower: M sized vector of lower weights.
        upper: M sized vector of upper weights.
        right: True for the maximum (right end point), False for the minimum (left end point).

    Returns:
        The end point. 0.0 when every upper weight is zero (no rule fires), as `center_of_masses` of a
        rule base with nothing firing is reported by the callers.
    """
    centroids = np.asarray(centroids, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if np.sum(upper) == 0:
        return 0.0

    order = np.argsort(centroids, kind='stable')
    z = centroids[order]
    lower = lower[order]
    upper = upper[order]
    head, tail = (lower, upper) if right else (upper, lower)

    # Switch point k: weights `head` for the first k sorted centroids and `tail` for the rest (k = 0..M).
    zero = np.zeros(1)
    numerator = (np.concatenate((zero, np.cumsum(head * z)))
                 + np.concatenate((np.cumsum((tail * z)[::-1])[::-1], zero)))
    denominator = (np.concatenate((zero, np.cumsum(head)))
                   + np.concatenate((np.cumsum(tail[::-1])[::-1], zero)))

    valid = denominator > 0
    if not np.any(valid):  # pragma: no cover - only with NaN memberships
        return np.nan
    values = numerator[valid] / denominator[valid]
    return float(np.max(values) if right else np.min(values))


def consequent_centroid_r(antecedent_memberships: np.array, centroids_r: np.array) -> float:
    """
    Computes the right component of a centroid of an IV fuzzy set using the centroids of the consequents and
    the antecedents memberships. It is the maximum, over every choice of a weight in [lower, upper] per rule, of
    the weighted mean of the rule centroids, computed exactly (Karnik and Mendel, evaluating every switch point
    of the sorted centroids instead of iterating).

    Args:
        antecedent_memberships: M x 2 matrix. M rules and iv dimension (2). Vector of memberships.
        centroids_r: M sized vector. Contains the referencial values, in any order.

    Returns:
        the right end point of the IV centroid. 0.0 if no rule fires (every upper membership is zero).
    """
    return _switch_point_bound(centroids_r, antecedent_memberships[:, 0], antecedent_memberships[:, 1], True)


def consequent_centroid_l(antecedent_memberships: np.array, centroids_l: np.array) -> float:
    """
    Computes the left component of a centroid of an IV fuzzy set using the centroids of the consequents and
    the antecedent memberships. It is the minimum, over every choice of a weight in [lower, upper] per rule, of
    the weighted mean of the rule centroids, computed exactly (Karnik and Mendel, evaluating every switch point
    of the sorted centroids instead of iterating).

    Args:
        antecedent_memberships: M x 2 matrix. M rules and iv dimension (2). Vector of memberships.
        centroids_l: M sized vector. Contains the referencial values, in any order.

    Returns:
        the left end point of the IV centroid. 0.0 if no rule fires (every upper membership is zero).
    """
    return _switch_point_bound(centroids_l, antecedent_memberships[:, 0], antecedent_memberships[:, 1], False)


def compute_centroid_iv(z: np.array, memberships: np.array) -> np.array:
    """
    Computes Karnik and Mendel algorithm to find the centroid of a iv fuzzy set. 

    Args:
        z: Vector of the referencial values.
        memberships: vector of the fuzzy memberships.

    Returns:
        The centroid.
    """
    res = np.zeros((2,))
    res[0] = compute_centroid_t2_l(z, memberships)
    res[1] = compute_centroid_t2_r(z, memberships)
    return res


def consequent_centroid(antecedent_memberships: np.array, centroids: np.array) -> np.array:
    """
    Computes Karnik and Mendel algorithm to find the centroid of a consequent iv fuzzy set given the centroids of the consequents
    and the antecedents memberships. 

    Args:
        antecedent_memberships: M x 2 matrix. M rules and iv dimension (2). Vector of memberships.
        centroids: M x 2 matrix. M rules and iv dimension (2). Vector of centroids.

    Returns:
        The centroid.
    """
    centroids_l = centroids[:, 0]
    centroids_r = centroids[:, 1]
    res = np.zeros((2,))

    res[0] = consequent_centroid_l(antecedent_memberships, centroids_l)
    res[1] = consequent_centroid_r(antecedent_memberships, centroids_r)

    return res




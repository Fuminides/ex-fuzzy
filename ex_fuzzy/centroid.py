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

    return _switch_point_bound(z, memberships[:, 0], memberships[:, 1], False, grid=True)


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

    return _switch_point_bound(z, memberships[:, 0], memberships[:, 1], True, grid=True)


def _switch_point_bound(centroids: np.array, lower: np.array, upper: np.array, right: bool,
                        grid: bool = False) -> float:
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
        grid: True when the centroids are probably increasing already (a grid of referencial values), so that
            looking before sorting pays.

    Returns:
        The end point. 0.0 when every upper weight is zero (no rule fires), as `center_of_masses` of a
        rule base with nothing firing is reported by the callers.
    """
    centroids = np.asarray(centroids, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if np.sum(upper) == 0:
        return 0.0

    z, lower, upper = _sorted_by_centroid(centroids, lower, upper, grid)
    return _end_point(z, lower, upper, lower * z, upper * z, right)


def _sorted_by_centroid(centroids: np.array, lower: np.array, upper: np.array, check_sorted: bool) -> tuple:
    """
    The centroids in increasing order with their weights, as ``(z, lower, upper)``.

    The sort is stable, so values that are increasing already (ties included) are their own order: with
    ``check_sorted`` (and three vectors of one length) they are returned as they are, which saves the
    permutation of three arrays. NaN is not ``>=`` anything, so it always takes the sort.
    """
    if (check_sorted and centroids.ndim == 1 and lower.shape == centroids.shape == upper.shape
            and np.all(centroids[1:] >= centroids[:-1])):
        return centroids, lower, upper
    order = np.argsort(centroids, kind='stable')
    return centroids[order], lower[order], upper[order]


def _end_point(z: np.array, lower: np.array, upper: np.array, lower_z: np.array, upper_z: np.array,
               right: bool) -> float:
    """
    The end point of :func:`_switch_point_bound` for centroids ``z`` in increasing order, given the products
    ``lower * z`` and ``upper * z`` (they are the same for both end points, so a caller may compute them once).
    """
    head, tail = (lower, upper) if right else (upper, lower)
    head_z, tail_z = (lower_z, upper_z) if right else (upper_z, lower_z)

    # Switch point k: weights `head` for the first k sorted centroids and `tail` for the rest (k = 0..M).
    zero = np.zeros(1)
    numerator = (np.concatenate((zero, np.cumsum(head_z)))
                 + np.concatenate((np.cumsum(tail_z[::-1])[::-1], zero)))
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
    # What compute_centroid_t2_l and _r do, with what they share done once: the test for an empty set, the test
    # for no upper weight, the order of the grid and the products of the weights with it.
    if np.sum(np.mean(memberships, axis=1)) == 0:
        res[:] = np.nan
        return res

    z = np.asarray(z, dtype=float)
    lower = np.asarray(memberships[:, 0], dtype=float)
    upper = np.asarray(memberships[:, 1], dtype=float)
    if np.sum(upper) == 0:
        return res

    z, lower, upper = _sorted_by_centroid(z, lower, upper, True)
    lower_z, upper_z = lower * z, upper * z
    res[0] = _end_point(z, lower, upper, lower_z, upper_z, False)
    res[1] = _end_point(z, lower, upper, lower_z, upper_z, True)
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




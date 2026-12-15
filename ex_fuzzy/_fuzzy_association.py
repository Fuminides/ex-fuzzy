"""
Fuzzy association rule classification on fixed fuzzy partitions.

This module implements the rule-generation and rule-selection stages of the
FARC-HD family of fuzzy association rule classifiers (Alcalá-Fdez, Alcalá and
Herrera, IEEE Transactions on Fuzzy Systems 19(5), 2011):

1. Candidate rules are enumerated per class up to a maximum number of
   conditions and filtered by class support, confidence and penalized
   certainty factor.
2. A covering-based subgroup-discovery prescreen keeps a diverse pool of rules
   per class, ranking them by weighted relative accuracy and down-weighting
   samples that are already covered. Every class keeps some candidates.
3. Rules carry their penalized certainty factor as a weight. As in Ex-Fuzzy's
   regression, rules combine additively (every matching rule votes) or
   sufficiently (only each sample's strongest rule decides).
4. A genetic algorithm selects a compact subset of the pool that maximizes
   training macro F1, the objective of Ex-Fuzzy's genetic classifier. Accuracy
   would favour the empty rule base on skewed classes, where the samples no
   rule fires on already take the majority class. Because candidate firing
   strengths are fixed, whole populations are scored from one precomputed
   firing matrix without building rule-base objects.

Rule firing uses the product t-norm, matching Ex-Fuzzy's Type-1 rule bases.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from ._fitness import _macro_f1

#: Float64 entries of firing kept per mining or scoring call.
MEMORY_BUDGET = 32_000_000
#: Fewer training samples than this, per rule mode: ``select_rules`` scores a population with the dense
#: ``(individuals, samples, rules)`` product instead of mask by mask. The per-mask route pays a fixed number of
#: NumPy calls per mask whatever ``n`` is, so below the crossover the dense product is faster. Measured as the
#: whole ``select_rules`` call (same pool and seed, so the same masks) forced to each route, on random row
#: subsamples of 40 to 600 rows of diabetes, credit-g, anneal and MIC (pools of 22 to 150 rules, 2 to 8 classes),
#: efficiency cores under load, minimum of 3 interleaved repeats: additive crosses at 200 to 250 rows
#: (sufficient 100 to 200, hence 125; anneal, whose samples collapse to few distinct rows, crosses earlier).
#: Both routes give the same bits.
DENSE_SCORING_SAMPLES = {'additive': 225, 'sufficient': 125}
#: Share of the samples that must repeat another one for ``select_rules`` to score the distinct samples only.
#: Measured on the pools of default fits (splice, credit-g, heloc, anneal, MIC, SDSS17 with 8,000 rows) with
#: grouping forced on and off over 900 real masks: the one-off cost is under 10 ms (33 ms at 8,000 rows) and
#: grouping was never slower beyond noise, down to 3% repeated samples; below the limit the gain cannot repay it.
GROUPING_MIN_REPEATS = 0.1
RULE_MODES = ("additive", "sufficient")


def membership_matrices(partitions, X: np.ndarray) -> list[np.ndarray]:
    """Membership of every sample to every term: one ``(n_terms, n)`` array per feature."""
    memberships = []
    for index, variable in enumerate(partitions):
        values = np.asarray(variable(X[:, index]), dtype=float)
        if values.ndim == 1:
            values = values[None, :]
        memberships.append(values)
    return memberships


def rule_firing(memberships: list[np.ndarray], features, terms, n_samples: int) -> np.ndarray:
    """Product-t-norm firing of each rule, shape ``(n_rules, n_samples)``."""
    firing = np.empty((len(features), n_samples))
    for row, (rule_features, rule_terms) in enumerate(zip(features, terms)):
        current = memberships[rule_features[0]][rule_terms[0]]
        for feature, term in zip(rule_features[1:], rule_terms[1:]):
            current = current * memberships[feature][term]
        firing[row] = current
    return firing


def _empty_pool() -> dict:
    return dict(features=[], terms=[], consequent=np.zeros(0, int), weight=np.zeros(0),
                confidence=np.zeros(0), support=np.zeros(0), quality=np.zeros(0), firing=None)


def _concat(blocks: dict) -> dict:
    pool = dict(features=sum(blocks['features'], []), terms=sum(blocks['terms'], []))
    for key in ('consequent', 'weight', 'confidence', 'support', 'quality'):
        pool[key] = np.concatenate(blocks[key]) if blocks[key] else np.zeros(0)
    pool['consequent'] = pool['consequent'].astype(int)
    pool['firing'] = np.vstack(blocks['firing']) if blocks['firing'] else None
    return pool


def _take(pool: dict, rows) -> dict:
    rows = np.asarray(rows, dtype=int)
    out = dict(features=[pool['features'][r] for r in rows], terms=[pool['terms'][r] for r in rows])
    for key in ('consequent', 'weight', 'confidence', 'support', 'quality'):
        out[key] = pool[key][rows]
    out['firing'] = pool['firing'][rows] if pool['firing'] is not None else None
    return out


def _merge(pools: list[dict]) -> dict:
    blocks = {key: [] for key in ('features', 'terms', 'consequent', 'weight', 'confidence',
                                  'support', 'quality', 'firing')}
    for pool in pools:
        if len(pool['consequent']) == 0:
            continue
        for key in blocks:
            blocks[key].append(pool[key])
    return _concat(blocks) if blocks['consequent'] else _empty_pool()


def _combinations(memberships, max_conditions: int):
    """Yield ``(feature_tuple, term_shape, firing)`` with firing of shape ``(n_terms_product, n)``."""
    n_features = len(memberships)
    n = memberships[0].shape[1]
    for depth in range(1, min(max_conditions, n_features) + 1):
        for feature_tuple in itertools.combinations(range(n_features), depth):
            firing = memberships[feature_tuple[0]]
            shape = [firing.shape[0]]
            for feature in feature_tuple[1:]:
                other = memberships[feature]
                firing = (firing[:, None, :] * other[None, :, :]).reshape(-1, n)
                shape.append(other.shape[0])
            yield feature_tuple, shape, firing


#: Largest table of term-index keys built to test the sub-rules of a rule; beyond it the keys are searched.
_KEY_TABLE_SIZE = 1 << 16


def _row_keys(terms: np.ndarray, base: int) -> np.ndarray:
    """Encode each row of small term indices as one integer, for set membership tests."""
    weights = base ** np.arange(terms.shape[1] - 1, -1, -1, dtype=np.int64)
    return terms.astype(np.int64) @ weights


def mine_candidates(memberships, y_index: np.ndarray, n_classes: int, max_conditions: int = 3,
                    min_support: float = 0.05, min_confidence: float = 0.5, min_weight: float = 0.0,
                    per_class_cap: int = None, memory_budget: int = MEMORY_BUDGET,
                    prune: bool = None, only_class: int = None) -> dict:
    """
    Enumerate fuzzy association rules and keep the promising ones per class.

    A rule's consequent is its most confident class. It is kept when its class
    support (covered class mass over class size) reaches ``min_support``, its
    confidence reaches ``min_confidence`` and beats the class prior, and its
    penalized certainty factor ``2 * confidence - 1`` exceeds ``min_weight``.
    At most ``per_class_cap`` rules per class are kept, ranked by weighted
    relative accuracy, so memory stays bounded on large problems.

    With ``prune=True`` the search is pruned Apriori-style. Adding a condition
    multiplies firing by a membership of at most one, so a rule's support for
    every class can only shrink. A rule is therefore only extended when its
    best class support reaches ``min_support`` and all of its shorter sub-rules
    were extended too. This keeps the same candidates as the exhaustive search
    (``prune=False``), in the same order and with the same firing values, while
    making rules with four or five conditions affordable. Statistics can differ
    by floating-point round-off, which may break near-ties differently, so the
    default ``prune=None`` enumerates exhaustively up to three conditions (the
    published benchmark configuration) and prunes only deeper searches.

    With ``only_class`` the returned pool holds that class's rules alone, the
    same rows, in the same order and with the same values, as filtering the
    full pool. The statistics still use every class (a rule's consequent is
    its most confident class); the other classes are not stored, trimmed or
    given a fallback.
    """
    if prune is None:
        prune = max_conditions > 3
    n = len(y_index)
    onehot = np.eye(n_classes)[y_index]
    class_mass = np.maximum(onehot.sum(0), 1e-12)
    prior = class_mass / n
    if per_class_cap is None:
        per_class_cap = int(max(50, min(2000, memory_budget // max(1, n * n_classes))))
    blocks = {c: {key: [] for key in ('features', 'terms', 'consequent', 'weight', 'confidence',
                                      'support', 'quality', 'firing')} for c in range(n_classes)}
    stored = np.zeros(n_classes, dtype=int)

    def score(feature_tuple, terms, firing):
        """Keep the promising rules of one feature combination; return their class mass."""
        total = firing.sum(1)
        covered = total > 1e-12
        by_class = firing @ onehot
        confidence = np.zeros_like(by_class)
        np.divide(by_class, total[:, None], out=confidence, where=covered[:, None])
        consequent = confidence.argmax(1)
        rows = np.arange(len(consequent))
        conf = confidence[rows, consequent]
        support = by_class[rows, consequent] / class_mass[consequent]
        weight = 2.0 * conf - 1.0
        keep = (covered & (support >= min_support) & (conf >= min_confidence)
                & (conf > prior[consequent]) & (weight > min_weight))
        if only_class is not None:
            keep &= consequent == only_class
        if not keep.any():
            return by_class
        quality = (total / n) * (conf - prior[consequent])
        for c in np.unique(consequent[keep]):
            chosen = np.flatnonzero(keep & (consequent == c))
            block = blocks[c]
            block['features'].append([feature_tuple] * len(chosen))
            block['terms'].append([tuple(int(t) for t in terms[r]) for r in chosen])
            block['consequent'].append(np.full(len(chosen), c))
            block['weight'].append(weight[chosen])
            block['confidence'].append(conf[chosen])
            block['support'].append(support[chosen])
            block['quality'].append(quality[chosen])
            block['firing'].append(firing[chosen])
            stored[c] += len(chosen)
            if stored[c] > 2 * per_class_cap:            # bound memory as mining proceeds
                pool = _concat(block)
                best = np.argsort(-pool['quality'], kind='stable')[:per_class_cap]
                trimmed = _take(pool, best)
                blocks[c] = {key: [trimmed[key]] for key in trimmed}
                blocks[c]['features'] = [trimmed['features']]
                blocks[c]['terms'] = [trimmed['terms']]
                stored[c] = per_class_cap
        return by_class

    if not prune:
        for feature_tuple, shape, firing in _combinations(memberships, max_conditions):
            terms = np.stack(np.unravel_index(np.arange(firing.shape[0]), shape), axis=1)
            score(feature_tuple, terms, firing)
    else:
        n_features = len(memberships)
        depth_limit = min(max_conditions, n_features)
        base = max(m.shape[0] for m in memberships) + 1
        # A tiny tolerance keeps borderline rules extendable, so rounding can never
        # prune a branch the exhaustive search would keep.
        threshold = min_support * (1.0 - 1e-9)
        previous = {}
        for depth in range(1, depth_limit + 1):
            current = {}
            for feature_tuple in itertools.combinations(range(n_features), depth):
                if depth == 1:
                    feature = feature_tuple[0]
                    terms = np.arange(memberships[feature].shape[0])[:, None]
                    firing = memberships[feature]
                else:
                    parent = previous.get(feature_tuple[:-1])
                    if parent is None:
                        continue
                    parent_terms, parent_firing, _ = parent
                    last = feature_tuple[-1]
                    n_last = memberships[last].shape[0]
                    parent_rows = np.repeat(np.arange(len(parent_terms)), n_last)
                    terms = np.hstack([parent_terms[parent_rows],
                                       np.tile(np.arange(n_last), len(parent_terms))[:, None]])
                    alive = np.ones(len(terms), dtype=bool)
                    for drop in range(depth - 1):                 # every other shorter sub-rule
                        sibling = previous.get(feature_tuple[:drop] + feature_tuple[drop + 1:])
                        if sibling is None:
                            alive[:] = False
                            break
                        keys = _row_keys(np.delete(terms, drop, axis=1), base)
                        if base ** (depth - 1) <= _KEY_TABLE_SIZE:
                            known = np.zeros(base ** (depth - 1), dtype=bool)
                            known[sibling[2]] = True
                            alive &= known[keys]
                        else:
                            alive &= np.isin(keys, sibling[2])
                    if not alive.any():
                        continue
                    terms, parent_rows = terms[alive], parent_rows[alive]
                    firing = parent_firing[parent_rows] * memberships[last][terms[:, -1]]
                by_class = score(feature_tuple, terms, firing)
                if depth < depth_limit:
                    extendable = (by_class / class_mass).max(1) >= threshold
                    if extendable.any():
                        survivors = terms[extendable]
                        # A tuple ending in the last feature has nothing to extend it: its firing is not kept.
                        stored_firing = firing[extendable] if feature_tuple[-1] < n_features - 1 else None
                        current[feature_tuple] = (survivors, stored_firing, _row_keys(survivors, base))
            previous = current

    pools = []
    for c in range(n_classes) if only_class is None else [only_class]:
        if stored[c] == 0:
            pools.append(best_rules_for_class(memberships, y_index, n_classes, c, min(2, max_conditions)))
            continue
        pool = _concat(blocks[c])
        best = np.argsort(-pool['quality'], kind='stable')[:per_class_cap]
        pools.append(_take(pool, best))
    return _merge(pools)


def best_rules_for_class(memberships, y_index: np.ndarray, n_classes: int, target: int,
                         max_conditions: int = 2, count: int = 5) -> dict:
    """
    Relaxed fallback: the best short rules for a class that passed no threshold.

    Rules are forced to predict ``target`` and ranked by weighted relative
    accuracy. Their weight is floored at a small positive value so they can
    still win where no other rule fires.
    """
    n = len(y_index)
    is_target = (y_index == target).astype(float)
    target_mass = max(is_target.sum(), 1e-12)
    prior = target_mass / n
    best = []
    for feature_tuple, shape, firing in _combinations(memberships, max_conditions):
        total = firing.sum(1)
        covered = total > 1e-12
        in_target = firing @ is_target
        conf = np.divide(in_target, total, out=np.zeros_like(total), where=covered)
        quality = np.where(covered, (total / n) * (conf - prior), -np.inf)
        term_grid = np.stack(np.unravel_index(np.arange(len(total)), shape), axis=1)
        for r in np.argsort(-quality, kind='stable')[:count]:
            if not np.isfinite(quality[r]):
                break
            best.append((quality[r], feature_tuple, tuple(int(t) for t in term_grid[r]), conf[r],
                         in_target[r] / target_mass, firing[r]))
    best.sort(key=lambda item: -item[0])
    best = best[:count]
    if not best:
        return _empty_pool()
    return dict(features=[b[1] for b in best], terms=[b[2] for b in best],
                consequent=np.full(len(best), target, dtype=int),
                weight=np.array([max(2.0 * b[3] - 1.0, 1e-3) for b in best]),
                confidence=np.array([b[3] for b in best]), support=np.array([b[4] for b in best]),
                quality=np.array([b[0] for b in best]), firing=np.vstack([b[5] for b in best]))


def prescreen(pool: dict, y_index: np.ndarray, n_classes: int, per_class: int,
              cover_times: float = 2.0, max_scan: int = 500) -> dict:
    """
    Covering-based subgroup discovery over each class's candidates.

    Repeatedly picks the rule with the best weighted relative accuracy, then
    lowers the weight of the class samples it covers (weight ``1 / (1 + k)``
    after fuzzy coverage ``k``), until ``per_class`` rules are chosen, no rule
    adds positive accuracy, or every class sample is covered ``cover_times``.
    Only the ``max_scan`` best rules of a class by unweighted quality are
    scanned, which bounds the cost on large problems.
    """
    n = len(y_index)
    chosen_rows = []
    for c in range(n_classes):
        rows = np.flatnonzero(pool['consequent'] == c)
        if rows.size == 0:
            continue
        rows = rows[np.argsort(-pool['quality'][rows], kind='stable')[:max_scan]]
        F = pool['firing'][rows]
        positives = y_index == c
        F_positive = F[:, positives]                         # unchanged between picks: copied once
        prior = max(positives.mean(), 1e-12)
        weights = np.ones(n)
        coverage = np.zeros(n)
        available = np.ones(len(rows), dtype=bool)
        picked = []
        for _ in range(min(per_class, len(rows))):
            cover = F @ weights
            positive = F_positive @ weights[positives]
            conf = np.divide(positive, cover, out=np.zeros_like(cover), where=cover > 0)
            wracc = (cover / weights.sum()) * (conf - prior)
            wracc[~available | (cover <= 0)] = -np.inf
            best = int(np.argmax(wracc))
            if not np.isfinite(wracc[best]) or wracc[best] <= 0:
                break
            picked.append(best)
            available[best] = False
            coverage[positives] += F_positive[best]
            weights[positives] = 1.0 / (1.0 + coverage[positives])
            if np.all(coverage[positives] >= cover_times):
                break
        if not picked:
            picked = [0]                                     # best unweighted rule of the class
        chosen_rows.extend(rows[picked].tolist())
    return _take(pool, sorted(chosen_rows, key=lambda r: (pool['consequent'][r], r)))


def class_scores(firing: np.ndarray, weights: np.ndarray, consequents: np.ndarray, n_classes: int,
                 rule_mode: str) -> np.ndarray:
    """
    Class scores ``(n_samples, n_classes)`` of one rule set.

    ``firing`` has shape ``(n_rules, n_samples)``. ``additive`` sums each
    class's weighted firing; ``sufficient`` keeps each class's strongest
    weighted rule, so each sample's single strongest rule decides.
    """
    association = firing * weights[:, None]
    scores = np.zeros((firing.shape[1], n_classes))
    for c in range(n_classes):
        rows = consequents == c
        if rows.any():
            scores[:, c] = association[rows].max(0) if rule_mode == "sufficient" else association[rows].sum(0)
    return scores


def predict_from_scores(scores: np.ndarray, default_class: int) -> np.ndarray:
    """Arg-max class, or ``default_class`` where no rule fires."""
    prediction = scores.argmax(1)
    prediction[scores.max(1) <= 0.0] = default_class
    return prediction


def _population_predictions(association: np.ndarray, masks: np.ndarray, run_starts: np.ndarray,
                            run_classes: np.ndarray, n_classes: int, default_class: int,
                            rule_mode: str) -> np.ndarray:
    """Predictions ``(n_individuals, n_samples)`` for rule masks over a class-sorted pool."""
    selected = masks[:, None, :] * association[None, :, :]    # (p, n, N)
    if rule_mode == "sufficient":
        grouped = np.maximum.reduceat(selected, run_starts, axis=2)
    else:
        grouped = np.add.reduceat(selected, run_starts, axis=2)
    scores = np.zeros(selected.shape[:2] + (n_classes,))
    scores[:, :, run_classes] = grouped
    prediction = scores.argmax(2)
    prediction[scores.max(2) <= 0.0] = default_class
    return prediction


def _pairwise_plan(lo: int, m: int):
    """
    Order in which NumPy adds the ``m`` values at positions ``lo, lo + 1, ...`` (``DOUBLE_pairwise_sum``).

    Fewer than 8 values are added left to right; up to 128, eight accumulators take every eighth value of the
    first ``m - m % 8`` and are combined as ``((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))``, then the last
    ``m % 8`` values are added left to right; above that the values are split at ``m // 2`` rounded down to a
    multiple of 8 and the two halves are added.
    """
    if m < 8:
        return ('sequence', tuple(range(lo, lo + m)))
    if m <= 128:
        full = m - m % 8
        return ('lanes', tuple(tuple(range(lo + j, lo + full, 8)) for j in range(8)),
                tuple(range(lo + full, lo + m)))
    half = m // 2
    half -= half % 8
    return ('split', _pairwise_plan(lo, half), _pairwise_plan(lo + half, m - half))


def _add(a, b):
    """``a + b`` where ``None`` stands for an all-zero vector (adding zeros is exact)."""
    return b if a is None else (a if b is None else a + b)


def _add_selected(rows: np.ndarray, chosen, positions, total=None):
    for position in positions:
        if chosen[position]:
            total = _add(total, rows[position])
    return total


def _pairwise_selected(rows: np.ndarray, chosen, plan):
    kind = plan[0]
    if kind == 'sequence':
        return _add_selected(rows, chosen, plan[1])
    if kind == 'lanes':
        r = [_add_selected(rows, chosen, lane) for lane in plan[1]]
        total = _add(_add(_add(r[0], r[1]), _add(r[2], r[3])), _add(_add(r[4], r[5]), _add(r[6], r[7])))
        return _add_selected(rows, chosen, plan[2], total)
    return _add(_pairwise_selected(rows, chosen, plan[1]), _pairwise_selected(rows, chosen, plan[2]))


def _additive_run_plan(start: int, end: int):
    """Plan of the additions ``np.add.reduceat`` does over ``[start, end)``: the first value plus the pairwise rest."""
    return _pairwise_plan(start + 1, end - start - 1) if end - start > 1 else None


def _additive_run_sum(rows: np.ndarray, chosen, start: int, plan):
    """
    Sum of the chosen rows of one class run, or ``None`` when none is chosen.

    Same additions in the same order as ``np.add.reduceat`` over ``mask * rows`` along the run: an unchosen row
    adds ``+0.0`` there, which changes no value, so it is left out of the unchanged bracketing. ``rows`` holds one
    pool rule per row (rule-major), ``chosen`` the mask as a list of bools.
    """
    first = rows[start] if chosen[start] else None
    return first if plan is None else _add(first, _pairwise_selected(rows, chosen, plan))


def _group_identical_rows(rows: np.ndarray, memory_budget: int):
    """
    Group the samples whose columns of ``rows`` (one pool rule per row) are bit-identical.

    Returns ``(first, inverse)``, the first sample of each group and every sample's group, or ``None`` when fewer
    than a tenth of the samples repeat another. A hash proposes the groups and the bytes confirm them, so a
    collision only means no grouping.
    """
    n_rules, n = rows.shape
    bits = rows.view(np.uint64)
    multipliers = np.random.default_rng(0x9E3779B9).integers(1, 2 ** 63, n_rules, dtype=np.uint64) * 2 + 1
    block = max(1, memory_budget // max(1, n))
    digest = np.zeros(n, dtype=np.uint64)
    for start in range(0, n_rules, block):                   # integer arithmetic modulo 2**64: order-free
        digest += (bits[start:start + block] * multipliers[start:start + block, None]).sum(0, dtype=np.uint64)
    _, first, inverse = np.unique(digest, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    if n - len(first) < GROUPING_MIN_REPEATS * n:
        return None
    representative = first[inverse]
    for start in range(0, n_rules, block):
        if not np.array_equal(bits[start:start + block][:, representative], bits[start:start + block]):
            return None
    return first, inverse


def _mask_scorer(association: np.ndarray, run_starts: np.ndarray, run_classes: np.ndarray,
                 y_index: np.ndarray, n_classes: int, default_class: int, rule_mode: str,
                 memory_budget: int = MEMORY_BUDGET):
    """
    Return ``score(masks)``: the training macro F1 of each rule mask, a ``(m, n_rules)`` bool array.

    ``association`` is ``(n_rules, n_samples)``, the pool's weighted firing, rule-major and C-contiguous. Every
    mask is scored from its selected rules only (see ``_additive_run_sum`` for the additive order), on the
    distinct association columns when enough repeat, with integer counts per (distinct column, class). Memory is
    a few ``(n_classes, n_samples)`` vectors, whatever the population size; ``memory_budget`` bounds the grouping
    and the dense route. The dense route (``score.route == 'dense'``) is taken for fewer than
    ``DENSE_SCORING_SAMPLES`` samples, and when a value is not finite (``mask * nan`` is ``nan`` there, not zero)
    or the array is not float64; both routes give the same bits.
    """
    n_rules, n = association.shape
    actual = np.bincount(y_index, minlength=n_classes)
    run_ends = np.r_[run_starts[1:], n_rules]
    small = n < DENSE_SCORING_SAMPLES['sufficient' if rule_mode == 'sufficient' else 'additive']
    if small or association.dtype != np.float64 or not np.isfinite(association).all():
        chunk = int(max(1, memory_budget // max(1, n * n_rules)))
        members = [y_index == c for c in range(n_classes)]

        def score_dense(masks):
            score = np.empty(len(masks))
            for start in range(0, len(masks), chunk):
                prediction = _population_predictions(association.T, masks[start:start + chunk].astype(float),
                                                     run_starts, run_classes, n_classes, default_class, rule_mode)
                predicted = np.stack([(prediction == c).sum(1) for c in range(n_classes)], axis=1)
                true_positive = np.stack([(prediction[:, member] == c).sum(1)
                                          for c, member in enumerate(members)], axis=1)
                score[start:start + chunk] = _macro_f1(true_positive, predicted,
                                                       np.broadcast_to(actual, predicted.shape))
            return score
        score_dense.route = 'dense'
        return score_dense

    grouping = _group_identical_rows(association, memory_budget)
    if grouping is None:
        rows, pair_row, pair_class, pair_count = association, np.arange(n), y_index, None
    else:
        first, inverse = grouping
        rows = np.ascontiguousarray(association[:, first])
        per_pair = np.bincount(inverse * n_classes + y_index, minlength=len(first) * n_classes)
        pairs = np.flatnonzero(per_pair)
        pair_row, pair_class, pair_count = pairs // n_classes, pairs % n_classes, per_pair[pairs]
    additive = rule_mode != "sufficient"
    plans = [(int(c), int(s), int(e), _additive_run_plan(int(s), int(e)) if additive else None)
             for c, s, e in zip(run_classes, run_starts, run_ends)]
    scores = np.zeros((n_classes, rows.shape[1]))

    def score(masks):
        predicted = np.empty((len(masks), n_classes), dtype=np.int64)
        true_positive = np.empty((len(masks), n_classes), dtype=np.int64)
        for i, mask in enumerate(masks):
            scores.fill(0.0)
            if additive:
                chosen = mask.tolist()
                for c, s, e, plan in plans:
                    total = _additive_run_sum(rows, chosen, s, plan)
                    if total is not None:
                        scores[c] = total
            else:
                # The old code's maximum also took the 0 of each unselected rule (0 * a), which only matters
                # when every selected value is negative; a class score of at most 0 never decides the
                # prediction (a positive score beats it, and if none is positive the default class is taken),
                # so the maximum over the selected rules alone gives the same predictions.
                for c, s, e, _ in plans:
                    picked = s + np.flatnonzero(mask[s:e])
                    if picked.size:
                        np.max(rows[picked], axis=0, out=scores[c])
            prediction = scores.argmax(0)
            prediction[scores.max(0) <= 0.0] = default_class
            counts = np.bincount(prediction[pair_row] * n_classes + pair_class, weights=pair_count,
                                 minlength=n_classes * n_classes).astype(np.int64).reshape(n_classes, n_classes)
            predicted[i] = counts.sum(1)                     # integer counts: order-safe
            true_positive[i] = np.diagonal(counts)
        return _macro_f1(true_positive, predicted, np.broadcast_to(actual, predicted.shape))
    score.route = 'per-mask'
    return score


def select_rules(pool: dict, y_index: np.ndarray, n_classes: int, default_class: int,
                 rule_mode: str = "additive", max_rules: int = None, rule_penalty: float = 1e-3,
                 n_gen: int = 100, pop_size: int = 60, patience: int = 20, rng=None,
                 memory_budget: int = MEMORY_BUDGET, deadline: float = None) -> np.ndarray:
    """
    Genetic selection of a rule subset maximizing training macro F1.

    Fitness is macro F1 (``ex_fuzzy._fitness._macro_f1``, as the genetic
    classifier's) minus ``rule_penalty`` times the number of rules per class.
    Samples that no selected rule fires on take ``default_class``. Masks
    larger than ``max_rules`` are repaired by keeping their highest-quality
    rules. The algorithm keeps the best ``pop_size`` of parents
    and children each generation, uses binary tournaments, uniform crossover
    and bit-flip mutation, and stops after ``patience`` generations without
    improvement, or at the end of the first generation that finishes after
    ``deadline`` (a ``time.perf_counter()`` value). The pool must be sorted by
    consequent.
    """
    rng = np.random.default_rng(rng)
    n_rules = len(pool['consequent'])
    if n_rules == 0:
        return np.zeros(0, dtype=bool)
    firing = pool['firing']                                  # (N, n)
    association = np.ascontiguousarray(firing * pool['weight'][:, None])    # (N, n), rule-major
    consequents = pool['consequent']
    if np.any(np.diff(consequents) < 0):
        raise ValueError("The rule pool must be sorted by consequent.")
    run_starts = np.flatnonzero(np.r_[True, np.diff(consequents) != 0])
    run_classes = consequents[run_starts]
    priority = np.argsort(-pool['quality'], kind='stable')

    def repair(masks):
        if max_rules is None:
            return masks
        for row in np.flatnonzero(masks.sum(1) > max_rules):
            keep = priority[masks[row, priority]][:max_rules]
            masks[row] = False
            masks[row, keep] = True
        return masks

    score_masks = _mask_scorer(association, run_starts, run_classes, y_index, n_classes, default_class,
                               rule_mode, memory_budget)
    scored = {}                                              # mask bytes -> macro F1: a pure function of the mask

    def evaluate(masks):
        keys = [mask.tobytes() for mask in masks]
        unseen = {}
        for index, key in enumerate(keys):
            if key not in scored and key not in unseen:
                unseen[key] = index
        if unseen:
            scored.update(zip(unseen, score_masks(masks[list(unseen.values())])))
        score = np.array([scored[key] for key in keys])
        return score - rule_penalty * masks.sum(1) / n_classes

    target = n_rules if max_rules is None else min(n_rules, max_rules)
    seeds = [np.ones(n_rules, dtype=bool)]
    per_class_best = np.zeros(n_rules, dtype=bool)
    for start, end in zip(run_starts, np.r_[run_starts[1:], n_rules]):
        per_class_best[start + int(np.argmax(pool['quality'][start:end]))] = True
    seeds.append(per_class_best)
    population = [*seeds]
    densities = np.clip(np.array([0.5, 2.0 * target / n_rules, target / n_rules]), 1.0 / n_rules, 1.0)
    while len(population) < pop_size:
        density = densities[len(population) % len(densities)]
        population.append(rng.random(n_rules) < density)
    population = repair(np.array(population[:pop_size]))
    fitness = evaluate(population)
    best, stale = fitness.max(), 0
    mutation = 1.0 / n_rules
    for _ in range(n_gen):
        first = rng.integers(pop_size, size=(pop_size, 2))
        second = rng.integers(pop_size, size=(pop_size, 2))
        parents_a = population[np.where(fitness[first[:, 0]] >= fitness[first[:, 1]], first[:, 0], first[:, 1])]
        parents_b = population[np.where(fitness[second[:, 0]] >= fitness[second[:, 1]], second[:, 0], second[:, 1])]
        children = np.where(rng.random((pop_size, n_rules)) < 0.5, parents_a, parents_b)
        children ^= rng.random((pop_size, n_rules)) < mutation
        children = repair(children)
        child_fitness = evaluate(children)
        merged = np.vstack([population, children])
        merged_fitness = np.concatenate([fitness, child_fitness])
        order = np.argsort(-merged_fitness, kind='stable')[:pop_size]
        population, fitness = merged[order], merged_fitness[order]
        if fitness[0] > best + 1e-12:
            best, stale = fitness[0], 0
        else:
            stale += 1
            if stale >= patience:
                break
        if deadline is not None and time.perf_counter() >= deadline:
            break
    return population[int(np.argmax(fitness))].copy()

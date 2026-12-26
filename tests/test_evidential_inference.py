"""
Tests for evidential (Dempster-Shafer) inference of ex_fuzzy.rule_import.RuleBasedClassifier (``RuleMasses``,
``evidential_rule_classifier``) and for the union set ``fuzzy_sets.unionFS`` its imports use.
"""
import json

import numpy as np
import pytest

from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import persistence
from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_protocol

EPS = ri.EVIDENCE_EPS


def _reference(memberships: np.ndarray, weights: np.ndarray, numerosity) -> tuple:
    """Fuzzy-UCS's own combination (``FuzzyUCSDS._mass`` and ``predict_proba``) for one row: the rules in order,
    ``memberships[r]`` their matching degrees. Returns ``(mass, proba)``."""
    n_classes = weights.shape[1]
    vacuous = np.zeros(n_classes + 1)
    vacuous[-1] = 1.0
    combined = None
    for mu, w, count in zip(memberships, weights, numerosity):
        if mu <= 0:
            continue
        mass = np.empty(n_classes + 1)
        mass[:-1] = w * mu
        mass[-1] = max(1.0 - mass[:-1].sum(), 0.0)
        mass /= max(mass.sum(), EPS)
        for _ in range(count):
            if combined is None:
                combined = mass.copy()
                continue
            left, right = combined, mass
            new = np.zeros_like(left)
            new[:-1] = left[:-1] * right[-1] + left[-1] * right[:-1] + left[:-1] * right[:-1]
            new[-1] = left[-1] * right[-1]
            total = float(new.sum())
            if total <= EPS:
                return vacuous, np.full(n_classes, 1.0 / n_classes)
            combined, conflict = new / total, max(0.0, 1.0 - total)
            if conflict >= 1.0 - EPS:
                return vacuous, np.full(n_classes, 1.0 / n_classes)
    mass = vacuous if combined is None else combined
    proba = np.clip(mass[:-1] + mass[-1] / n_classes, EPS, None)
    return mass, proba / proba.sum()


def _one_feature_model():
    """Two rules on one feature: a triangle peaking at 1 (weights 0.8 / 0.2, once) and the crisp interval (0.5, 3]
    (weights 0.1 / 0.9, twice)."""
    rules = [({0: fs.FS('near 1', [0.0, 1.0, 1.0, 2.0])}, [0.8, 0.2], 1),
             ({0: fs.intervalFS('(0.5, 3]', 0.5, 3.0)}, [0.1, 0.9], 2)]
    return ri.evidential_rule_classifier(rules, 1, classes=np.array(['a', 'b']))


def test_hand_computed_masses_and_probabilities():
    model = _one_feature_model()
    # x = 1.5: mu = 0.5 for the triangle, 1 for the interval. Commonalities 1 - mu (1 - w_c): (0.9, 0.6) and
    # (0.1, 0.9) twice, frames 0.5 and 0; their product (0.009, 0.486) with frame 0, divided by its total 0.495.
    masses = model.evidential_masses(np.array([[1.5]]))
    np.testing.assert_allclose(masses, [[0.009 / 0.495, 0.486 / 0.495, 0.0]], rtol=0, atol=1e-15)
    np.testing.assert_allclose(model.predict_proba(np.array([[1.5]])), [[0.009 / 0.495, 0.486 / 0.495]],
                               rtol=0, atol=1e-15)
    # x = 0.25: only the triangle (mu = 0.25): masses (0.2, 0.05) and frame 0.75; probabilities add half the frame.
    np.testing.assert_allclose(model.evidential_masses(np.array([[0.25]])), [[0.2, 0.05, 0.75]], rtol=0, atol=1e-15)
    np.testing.assert_allclose(model.predict_proba(np.array([[0.25]])), [[0.575, 0.425]], rtol=0, atol=1e-15)
    assert model.predict(np.array([[1.5], [0.25]])).tolist() == ['b', 'a']


def test_class_score_is_the_sum_of_log_commonalities():
    """With weights adding up to 1 the label is the argmax of sum_r n_r log(1 - mu_r (1 - w_rc))."""
    rng = np.random.default_rng(0)
    centers = rng.uniform(0, 10, size=12)
    weights = rng.dirichlet(np.ones(3), size=12)
    counts = rng.integers(1, 4, size=12)
    rules = [({0: fs.FS(f't{r}', [c - 2, c, c, c + 2])}, w, int(n)) for r, (c, w, n) in
             enumerate(zip(centers, weights, counts))]
    model = ri.evidential_rule_classifier(rules, 1)
    X = rng.uniform(0, 10, size=(300, 1))
    firing = model.firing(X)
    origin = model.masses.order
    mu = np.empty_like(firing)
    mu[:, np.arange(len(origin))] = firing[:, origin]     # back in the order the rules were given
    with np.errstate(divide='ignore'):
        score = (counts[None, :, None] * np.log(1 - mu[:, :, None] * (1 - weights[None]))).sum(axis=1)
    covered = (mu > 0).any(axis=1)
    np.testing.assert_array_equal(model.predict(X)[covered], np.argmax(score, axis=1)[covered])


def test_matches_the_fuzzy_ucs_combination_row_by_row():
    rng = np.random.default_rng(1)
    n_rules, n_classes = 15, 3
    weights = rng.dirichlet(np.ones(n_classes), size=n_rules)
    weights[:4] = np.eye(n_classes)[rng.integers(0, n_classes, size=4)]   # certain rules, as fresh Fuzzy-UCS rules
    counts = rng.integers(1, 6, size=n_rules)
    rules = []
    for r in range(n_rules):
        conditions = {}
        for feature in rng.choice(3, size=rng.integers(1, 4), replace=False):
            c = rng.uniform(-1, 1)
            conditions[int(feature)] = fs.FS(f'f{feature}r{r}', [c - 0.8, c - 0.1, c + 0.1, c + 0.8])
        rules.append((conditions, weights[r], int(counts[r])))
    model = ri.evidential_rule_classifier(rules, 3)
    X = rng.uniform(-1.5, 1.5, size=(400, 3))
    firing = model.firing(X)[:, model.masses.order]     # in the order given
    masses, proba = model.evidential_masses(X), model.predict_proba(X)
    for n in range(len(X)):
        expected_mass, expected_proba = _reference(firing[n], weights, counts)
        np.testing.assert_allclose(masses[n], expected_mass, rtol=0, atol=1e-12)
        np.testing.assert_allclose(proba[n], expected_proba, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(model.predict(X), np.argmax(proba, axis=1))


def test_vacuous_fallback_and_uncovered_rows():
    certain_a = ({0: fs.intervalFS('(0, 1]', 0.0, 1.0)}, [1.0, 0.0], 1)
    certain_b = ({0: fs.intervalFS('(0, 2]', 0.0, 2.0)}, [0.0, 1.0], 1)
    model = ri.evidential_rule_classifier([certain_a, certain_b], 1)
    X = np.array([[0.5], [1.5], [5.0]])
    # 0.5: both rules are certain of different classes, the conflict is 1: vacuous. 5.0: no rule fires: vacuous.
    np.testing.assert_array_equal(model.evidential_masses(X), [[0, 0, 1], [0, 1, 0], [0, 0, 1]])
    # 1.5: only the second rule; its certain class gets 1 and the other the floor EVIDENCE_EPS, then normalised.
    np.testing.assert_array_equal(model.predict_proba(X), [[0.5, 0.5], [EPS / (1 + EPS), 1 / (1 + EPS)], [0.5, 0.5]])
    assert model.predict(X).tolist() == [0, 1, 0]     # vacuous: the first class


def test_fallback_depends_on_the_order_as_in_fuzzy_ucs():
    """A near-certain combination meets a rule certain of the other class: the total of that step is 0.1 ** 20, at
    most EVIDENCE_EPS, so the row falls back to the vacuous mass; in the other order every step keeps a total of 0.1."""
    strong_a = ({0: fs.FS('a', [0.0, 1.0, 1.0, 2.0])}, [1.0, 0.0], 20)
    certain_b = ({0: fs.intervalFS('(0, 2]', 0.0, 2.0)}, [0.0, 1.0], 1)
    x = np.array([[0.9]])                                  # mu = 0.9 for the first rule, 1 for the second
    first_a = ri.evidential_rule_classifier([strong_a, certain_b], 1)
    first_b = ri.evidential_rule_classifier([certain_b, strong_a], 1)
    np.testing.assert_array_equal(first_a.evidential_masses(x), [[0.0, 0.0, 1.0]])
    np.testing.assert_allclose(first_b.evidential_masses(x), [[0.0, 1.0, 0.0]], atol=1e-15)
    assert first_a.predict(x).tolist() == [0] and first_b.predict(x).tolist() == [1]


def test_equal_rules_are_kept_and_a_rule_without_conditions_holds_everywhere():
    near = fs.FS('near 1', [0.0, 1.0, 1.0, 2.0])
    rules = [({0: near}, [0.7, 0.3], 1), ({0: near}, [0.6, 0.4], 3), ({}, [0.2, 0.8], 1)]
    model = ri.evidential_rule_classifier(rules, 1)
    assert len(model.rule_base.get_rules()) == 3
    assert [term.name for term in model.rule_base.antecedents[0]] == ['near 1', 'any', 'near 1 #2']
    X = np.array([[0.5], [1.0], [7.0]])
    firing = model.firing(X)[:, model.masses.order]
    np.testing.assert_allclose(firing, [[0.5, 0.5, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    for n in range(len(X)):
        np.testing.assert_allclose(model.predict_proba(X)[n:n + 1][0],
                                   _reference(firing[n], np.array([r[1] for r in rules]), [1, 3, 1])[1], atol=1e-15)


def test_save_and_load_keep_evidential_inference():
    model = _one_feature_model()
    text = ri.save_rule_classifier(model)
    document = json.loads(text)
    assert document['version'] == 4 and document['evidence']['numerosity'] == model.masses.numerosity.tolist()
    loaded = ri.load_rule_classifier(text)
    X = np.linspace(-1, 4, 51)[:, None]
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    np.testing.assert_array_equal(loaded.masses.order, model.masses.order)
    # A model without masses is still written as version 2, and loads without them.
    plain, _ = ri.rule_base_from_intervals([({0: (0.0, 1.0)}, 0), ({0: (1.0, 2.0)}, 1)], 1, 2)
    plain_document = json.loads(ri.save_rule_classifier(ri.RuleBasedClassifier(plain)))
    assert plain_document['version'] == 2 and 'evidence' not in plain_document
    assert ri.load_rule_classifier(json.dumps(plain_document)).masses is None


def test_union_set_is_the_maximum_and_persists():
    left = fs.FS('low', [-1e308, -1e307, 0.0, 1.0])
    right = fs.FS('high', [2.0, 3.0, 1e307, 1e308])
    union = fs.unionFS('low or high', [left, right])
    x = np.array([-5.0, 0.5, 1.5, 2.5, 9.0])
    np.testing.assert_array_equal(union.membership(x), np.maximum(left.membership(x), right.membership(x)))
    assert union.membership(2.5) == 0.5 and union.shape() == 'union'
    variable = fs.fuzzyVariable('x', [fs.productFS('mid', [fs.FS('mid', [0.0, 1.0, 2.0, 3.0])]), union])
    loaded = persistence.load_fuzzy_variables(persistence.save_fuzzy_variables([variable]))[0]
    assert isinstance(loaded[1], fs.unionFS) and loaded[1].name == 'low or high'
    np.testing.assert_array_equal(loaded.compute_memberships(x), variable.compute_memberships(x))
    with pytest.raises(ValueError):
        fs.unionFS('empty', [])


def test_rule_report_evidence_and_random_rule_base_work():
    rng = np.random.default_rng(2)
    rules = [({0: fs.FS('low', [-3, -1, -1, 1]), 1: fs.unionFS('ends', [fs.FS('l', [-9, -8, -2, -1]),
                                                                      fs.FS('r', [1, 2, 8, 9])])}, [0.9, 0.1], 2),
             ({0: fs.FS('high', [-1, 1, 1, 3])}, [0.2, 0.8], 1),
             ({1: fs.FS('mid', [-2, 0, 0, 2])}, [0.5, 0.5], 4)]
    model = ri.evidential_rule_classifier(rules, 2)
    X = rng.uniform(-3, 3, size=(200, 2))
    y = (X[:, 0] > 0).astype(int)
    report = rule_protocol.rule_report(model, X, y)
    assert report['inference'] == 'evidential' and report['link'] is None
    assert report['predictive']['accuracy'] == float(np.mean(model.predict(X) == y))
    assert len(report['rules']) == 3 and all('mean_class_mass' in row for row in report['rules'])
    evidence = rule_protocol.rule_evidence(model, X, y, n_permutations=99, random_state=0)
    assert len(evidence['rules']) == 3
    randomised = rule_protocol.random_rule_base(model, random_state=0)
    assert randomised.masses is not None
    np.testing.assert_array_equal(randomised.masses.class_weights, model.masses.class_weights)
    assert randomised.predict_proba(X).shape == (200, 2)


def test_invalid_masses_are_rejected():
    model = _one_feature_model()
    with pytest.raises(ValueError):
        ri.RuleMasses([[0.5, -0.1]])
    with pytest.raises(ValueError):
        ri.RuleMasses([[0.5, 0.5]], numerosity=[0])
    with pytest.raises(ValueError):
        ri.RuleMasses([[0.5, 0.5], [1, 0]], order=[0, 0])
    with pytest.raises(ValueError):
        ri.RuleBasedClassifier(model.rule_base, masses=ri.RuleMasses([[0.5, 0.5]]))
    with pytest.raises(ValueError):
        ri.RuleBasedClassifier(model.rule_base, masses=model.masses, rule_distributions=np.full((2, 2), 0.5))
    with pytest.raises(ValueError):
        model.explainable_predict(np.array([[1.0]]))

"""Mixture-of-rules inference (``inference='mixture'``): scores, parity of the default path, persistence, edges."""
import copy
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from ex_fuzzy import eval_rules as evr
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rule_mixture as rm
from ex_fuzzy import rules
from ex_fuzzy import utils
from ex_fuzzy._fitness import _class_counts, _macro_f1, _penalized_objective

NAMES = np.array(['setosa', 'versicolor', 'virginica'])


@pytest.fixture(scope='module')
def iris():
    return load_iris(return_X_y=True)


def _fit(X, y, **kwargs):
    model = evf.BaseFuzzyRulesClassifier(nRules=10, nAnts=2, **kwargs)
    return model.fit(X, y, n_gen=8, pop_size=16, random_state=0)


def _softmax(scores):
    exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


@pytest.mark.parametrize('non_negative', [False, True])
def test_scores_are_the_weighted_sum_of_the_firing_strengths(iris, non_negative):
    X, y = iris
    model = _fit(X, y, inference='mixture', mixture_non_negative=non_negative)
    firing = model.rule_base.compute_firing_strengths(X)
    W, b = model.mixture_.coef_, model.mixture_.intercept_
    assert W.shape == (len(model.rule_base.get_rules()), 3) and b.shape == (3,)

    manual = np.zeros((len(X), 3))
    for r in range(W.shape[0]):
        for c in range(3):
            manual[:, c] += W[r, c] * firing[:, r]
    manual += b
    scores = model.mixture_scores(X)
    np.testing.assert_allclose(scores, manual, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(model.predict(X), np.argmax(manual, axis=1))
    np.testing.assert_allclose(model.predict_proba(X), _softmax(manual), atol=1e-12)
    np.testing.assert_allclose(model.mixture_contributions(X).sum(axis=1) + b, scores, atol=1e-12)
    if non_negative:
        assert W.min() >= 0
        # A constant added to a rule's weights changes nothing, so the optimum leaves a zero in each row.
        assert np.all(W.min(axis=1) == 0)
    else:
        # With the L2 penalty the weights of each rule add up to zero over the classes.
        np.testing.assert_allclose(W.sum(axis=1), 0, atol=1e-6)
    assert abs(b.mean()) < 1e-12


def test_unconstrained_weights_are_scikit_learns_logistic_regression(iris):
    X, y = iris
    model = _fit(X, y, inference='mixture', mixture_C=0.5)
    firing = rm.rule_firing(model.rule_base, X)
    reference = LogisticRegression(C=0.5, tol=1e-10, max_iter=10_000).fit(firing, y)
    np.testing.assert_allclose(model.predict_proba(X), reference.predict_proba(firing), atol=1e-4)
    np.testing.assert_array_equal(model.predict(X), reference.predict(firing))


def test_default_inference_is_unchanged(iris):
    X, y = iris
    default = _fit(X, y)
    explicit = _fit(X, y, inference='winning_rule')
    mixture = _fit(X, y, inference='mixture')
    assert default.inference == 'winning_rule' and default.mixture_ is None and explicit.mixture_ is None
    # The search, its pruning and the rules are those of the winning-rule fit.
    text = default.rule_base.print_rules(True, bootstrap_results=False)
    assert explicit.rule_base.print_rules(True, bootstrap_results=False) == text
    assert mixture.rule_base.print_rules(True, bootstrap_results=False) == text
    assert np.array_equal(default.performance, mixture.performance)
    np.testing.assert_array_equal(explicit.predict(X), default.predict(X))
    np.testing.assert_array_equal(explicit.predict_proba(X), default.predict_proba(X))
    np.testing.assert_array_equal(mixture.rule_base.winning_rule_predict(X), default.predict(X))


def test_fit_mixture_gives_an_existing_model_the_weights_of_a_mixture_fit(iris):
    X, y = iris
    model = _fit(X, y)
    winning = model.predict(X)
    scores = model.rule_base.get_scores().copy()
    with pytest.raises(ValueError, match="set it first"):
        model.fit_mixture(X, y)
    model.set_params(inference='mixture').fit_mixture(X, y)
    fitted = _fit(X, y, inference='mixture')
    np.testing.assert_array_equal(model.mixture_.coef_, fitted.mixture_.coef_)
    np.testing.assert_array_equal(model.mixture_.intercept_, fitted.mixture_.intercept_)
    # The rules and their dominance scores stay; switching back gives the winning-rule predictions again.
    np.testing.assert_array_equal(model.rule_base.get_scores(), scores)
    model.set_params(inference='winning_rule')
    np.testing.assert_array_equal(model.predict(X), winning)


def test_pickle_round_trip_keeps_the_weights(iris):
    X, y = iris
    model = _fit(X, NAMES[y], inference='mixture', mixture_non_negative=True)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.mixture_.coef_, model.mixture_.coef_)
    np.testing.assert_array_equal(restored.mixture_.intercept_, model.mixture_.intercept_)
    np.testing.assert_array_equal(restored.mixture_scores(X), model.mixture_scores(X))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    assert set(model.predict(X)) <= set(NAMES)
    assert restored.get_params()['inference'] == 'mixture' and restored.mixture_non_negative


def test_a_classifier_pickled_before_the_option_existed_still_predicts(iris):
    X, y = iris
    model = _fit(X, y)
    expected = model.predict(X)
    for name in ('inference', 'mixture_C', 'mixture_non_negative', 'mixture_search', 'mixture_pruning',
                 'mixture_prune_threshold', 'mixture_'):
        model.__dict__.pop(name, None)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), expected)
    assert restored.get_params()['inference'] == 'winning_rule'
    # Searches pickled before the option existed pruned their candidates as winning-rule models.
    assert restored.get_params()['mixture_pruning'] == 'winning_rule'
    restored.set_params(inference='mixture').fit_mixture(X, y)
    assert restored.mixture_.coef_.shape == (len(restored.rule_base.get_rules()), 3)


def _hand_built(X):
    """Two rules of class 0, one of class 1, none of class 2; rule 1 uses a term outside the data (unweighted)."""
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    empty = fs.FS('Far away', [5.0, 6.0, 7.0, 8.0], [0.0, 8.0])
    variables[1] = fs.fuzzyVariable('x1', [*variables[1].linguistic_variables, empty])
    rule_lists = [[rules.RuleSimple([0, -1], 0), rules.RuleSimple([-1, 3], 0)],
                  [rules.RuleSimple([1, -1], 1)], []]
    master = rules.MasterRuleBase([rules.RuleBaseT1(variables, rule_list) for rule_list in rule_lists], ds_mode=1)
    return evf.BaseFuzzyRulesClassifier(precomputed_rules=master, inference='mixture')


def test_a_rule_that_never_fires_gets_no_weight_and_a_class_without_rules_is_predicted():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(600, 2))
    y = np.digitize(X[:, 0], [1 / 3, 2 / 3])  # class 2 = large x0, for which no rule exists
    model = _hand_built(X).fit_mixture(X, y)
    firing = rm.rule_firing(model.rule_base, X)
    assert np.all(firing[:, 1] == 0)
    np.testing.assert_array_equal(model.mixture_.coef_[1], 0.0)
    prediction = model.predict(X)
    assert np.any(prediction == 2) and np.mean(prediction == y) > 0.8
    assert not np.any(model.rule_base.winning_rule_predict(X) == 2)
    # Without the silent rule the scores are the same.
    alone = rm.RuleMixture().fit(firing[:, [0, 2]], y, 3)
    np.testing.assert_allclose(alone.scores(firing[:, [0, 2]]), model.mixture_scores(X), atol=1e-6)
    text = model.print_mixture(return_text=True)
    assert 'x1 IS Far away; strongest class: none' in text and 'Bias:' in text


def test_samples_that_fire_no_rule_follow_allow_unknown():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, size=(400, 2))
    y = np.digitize(X[:, 0], [1 / 3, 2 / 3])
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    rule_lists = [[rules.RuleSimple([0, -1], 0)], [rules.RuleSimple([1, -1], 1)], []]
    for allow_unknown in (False, True):
        master = rules.MasterRuleBase([rules.RuleBaseT1(variables, r) for r in rule_lists],
                                      allow_unknown=allow_unknown)
        model = evf.BaseFuzzyRulesClassifier(precomputed_rules=master, inference='mixture').fit_mixture(X, y)
        silent = ~np.any(rm.rule_firing(model.rule_base, X) > 0, axis=1)
        assert silent.any()
        expected = -1 if allow_unknown else int(np.argmax(model.mixture_.intercept_))
        assert np.all(model.predict(X)[silent] == expected)


def test_rules_with_the_same_antecedents_share_one_row_of_weights():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, size=(500, 2))
    y = np.digitize(X[:, 0], [0.5])
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    rule_lists = [[rules.RuleSimple([0, -1], 0)], [rules.RuleSimple([0, -1], 1), rules.RuleSimple([2, -1], 1)]]
    master = rules.MasterRuleBase([rules.RuleBaseT1(variables, r) for r in rule_lists])
    model = evf.BaseFuzzyRulesClassifier(precomputed_rules=master, inference='mixture').fit_mixture(X, y)
    np.testing.assert_array_equal(model.mixture_.duplicate_of_, [-1, 0, -1])
    np.testing.assert_array_equal(model.mixture_.coef_[1], 0.0)
    assert np.any(model.mixture_.coef_[0] != 0)
    assert 'same antecedents as rule 0' in model.print_mixture(return_text=True)


def test_changed_rules_need_new_weights(iris):
    X, y = iris
    model = _fit(X, y, inference='mixture')
    next(base for base in model.rule_base.rule_bases if base.rules).remove_rule(0)
    with pytest.raises(ValueError, match='call fit_mixture again'):
        model.predict(X)
    model.fit_mixture(X, y)
    assert len(model.predict(X)) == len(X)


def test_a_class_without_samples_cannot_be_fitted():
    with pytest.raises(ValueError, match='no training sample'):
        rm.RuleMixture().fit(np.ones((4, 1)), np.array([0, 0, 1, 1]), 3)
    with pytest.raises(ValueError, match='no training sample'):
        rm.RuleMixture().fit(np.ones((2, 1)), np.array([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]]), 3)


def test_target_probabilities_distil_a_model(iris):
    X, y = iris
    firing = rm.rule_firing(_fit(X, y, inference='mixture').rule_base, X)
    # One-hot targets are the labels they encode.
    on_labels = rm.RuleMixture(tol=1e-10).fit(firing, y, 3)
    one_hot = rm.RuleMixture(tol=1e-10).fit(firing, np.eye(3)[y], 3)
    np.testing.assert_allclose(one_hot.coef_, on_labels.coef_, atol=1e-6)
    np.testing.assert_allclose(one_hot.intercept_, on_labels.intercept_, atol=1e-6)
    # Soft targets are the cross-entropy fit of scikit-learn's logistic regression on replicated rows.
    teacher = LogisticRegression(C=0.01, max_iter=10_000).fit(X, y).predict_proba(X)  # an unsure teacher
    student = rm.RuleMixture(C=0.5, tol=1e-10).fit(firing, teacher, 3)
    rows, classes = np.repeat(firing, 3, axis=0), np.tile(np.arange(3), len(X))
    reference = LogisticRegression(C=0.5, tol=1e-10, max_iter=10_000).fit(
        rows, classes, sample_weight=teacher.ravel())
    np.testing.assert_allclose(student.softmax(firing), reference.predict_proba(firing), atol=1e-4)
    # The distilled weights keep the teacher's doubt; weights fitted on its labels do not.
    cross_entropy = lambda proba: -np.mean(np.sum(teacher * np.log(proba), axis=1))
    distilled = rm.RuleMixture(C=100.0).fit(firing, teacher, 3).softmax(firing)
    hardened = rm.RuleMixture(C=100.0).fit(firing, teacher.argmax(axis=1), 3).softmax(firing)
    assert cross_entropy(distilled) < cross_entropy(hardened)


@pytest.mark.parametrize('targets, message', [
    (np.full((4, 2), 0.4), 'sum to 1'),
    (np.array([[1.5, -0.5]] * 4), 'non-negative'),
    (np.full((4, 3), 1 / 3), 'expected'),
    (np.full((3, 2), 0.5), 'expected'),
])
def test_invalid_target_probabilities_are_rejected(targets, message):
    with pytest.raises(ValueError, match=message):
        rm.RuleMixture().fit(np.ones((4, 1)), targets, 2)


@pytest.mark.parametrize('pruning', ['mixture', 'winning_rule'])
def test_mixture_search_scores_candidates_as_the_final_mixture(iris, pruning):
    X, y = iris
    model = _fit(X, y, inference='mixture', mixture_search=True, mixture_non_negative=True, mixture_pruning=pruning)
    prediction = model.mixture_.predict(rm.rule_firing(model.rule_base, X))
    survivors = model.rule_base.get_rules()
    covered = np.count_nonzero(np.bincount(model.rule_base.get_consequents(), minlength=3))
    conditions = sum(np.count_nonzero(np.asarray(rule.antecedents) != -1) for rule in survivors)
    objective = _penalized_objective(_macro_f1(*_class_counts(y, prediction, 3)), covered, conditions, 3,
                                     10 * 2, model.alpha_, model.beta_)
    assert float(np.ravel(model.performance)[0]) == pytest.approx(float(objective), abs=1e-12)
    assert model.mixture_.coef_.min() >= 0
    if pruning == 'winning_rule':
        # Every survivor wins some training sample correctly, as in a winning-rule model.
        assert model.rule_base.pruning_tolerance == model.tolerance
        assert all(rule.accuracy > 0 for rule in survivors)


def _suppression_problem():
    """
    Class 0 is small x0, class 1 medium x0 and class 2 large x0, except where x1 is high, where it is class 1.

    Rule 3, 'x1 IS High' with consequent 2, never predicts a training sample correctly, but lowers class 2 in
    the mixture. Rule 4, 'x1 IS Far away', never fires.
    """
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, size=(900, 2))
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    empty = fs.FS('Far away', [5.0, 6.0, 7.0, 8.0], [0.0, 8.0])
    variables[1] = fs.fuzzyVariable('x1', [*variables[1].linguistic_variables, empty])
    y = np.digitize(X[:, 0], [1 / 3, 2 / 3])
    y[(y == 2) & (variables[1][2].membership(X[:, 1]) > 0)] = 1
    rule_lists = [[rules.RuleSimple([0, -1], 0)], [rules.RuleSimple([1, -1], 1)],
                  [rules.RuleSimple([2, -1], 2), rules.RuleSimple([-1, 2], 2), rules.RuleSimple([-1, 3], 2)]]
    master = rules.MasterRuleBase([rules.RuleBaseT1(variables, rule_list) for rule_list in rule_lists], ds_mode=1)
    return X, y, master


def _antecedents(rule_base):
    return [list(rule.antecedents) for rule in rule_base.get_rules()]


@pytest.mark.parametrize('non_negative', [False, True])
def test_mixture_pruning_keeps_a_rule_that_only_suppresses_and_drops_rules_without_effect(non_negative):
    X, y, master = _suppression_problem()
    # The winning-rule pruning deletes the suppressor: it never wins a sample correctly.
    winning = copy.deepcopy(master)
    evaluation = evr.evalRuleBase(winning, X, y)
    evaluation.add_rule_weights()
    evaluation.add_classification_metrics()
    assert winning.get_rules()[3].accuracy == 0.0
    winning.purge_rules(0.0)
    assert _antecedents(winning) == [[0, -1], [1, -1], [2, -1]]

    pruned = copy.deepcopy(master)
    mixture, firing = rm.prune_by_mixture(pruned, X, y, 3, 1.0, non_negative)
    # The suppressor stays; the rule that never fires has no effect and goes.
    assert _antecedents(pruned) == [[0, -1], [1, -1], [2, -1], [-1, 2]]
    centred = mixture.coef_ - mixture.coef_.mean(axis=1, keepdims=True)
    assert np.argmin(centred[3]) == 2 and centred[3, 2] < -1
    effects = rm.mixture_effects(mixture.coef_, firing)
    assert np.all(effects > rm.MIXTURE_PRUNE_THRESHOLD)
    # The survivors' weights are fitted again, from scratch, as fit_mixture would.
    refit = rm.RuleMixture(non_negative=non_negative).fit(rm.rule_firing(pruned, X), y, 3)
    np.testing.assert_array_equal(mixture.coef_, refit.coef_)
    np.testing.assert_array_equal(mixture.intercept_, refit.intercept_)
    np.testing.assert_array_equal(firing, rm.rule_firing(pruned, X))


def test_mixture_effects_are_the_largest_centred_contributions():
    X, y, master = _suppression_problem()
    firing = rm.rule_firing(master, X)
    mixture = rm.RuleMixture().fit(firing, y, 3)
    centred = mixture.coef_ - mixture.coef_.mean(axis=1, keepdims=True)
    contributions = firing[:, :, None] * centred[None]
    np.testing.assert_allclose(rm.mixture_effects(mixture.coef_, firing), np.abs(contributions).max(axis=(0, 2)),
                               rtol=0, atol=1e-15)
    assert rm.mixture_effects(mixture.coef_, firing)[4] == 0.0


def test_mixture_pruning_threshold_and_duplicates():
    X, y, master = _suppression_problem()
    # A rule with the antecedents of an earlier one shares its weight row, so it has no effect of its own.
    master.get_rulebases()[2].add_rule(rules.RuleSimple([0, -1], 2))
    pruned = copy.deepcopy(master)
    rm.prune_by_mixture(pruned, X, y, 3, 1.0, False, threshold=0.0)
    assert _antecedents(pruned) == [[0, -1], [1, -1], [2, -1], [-1, 2]]
    # A threshold above every effect deletes every rule.
    firing = rm.rule_firing(master, X)
    largest = rm.mixture_effects(rm.RuleMixture().fit(firing, y, 3, keys=rm.antecedent_keys(master)).coef_,
                                 firing).max()
    emptied = copy.deepcopy(master)
    assert rm.prune_by_mixture(emptied, X, y, 3, 1.0, False, threshold=largest) == (None, None)
    assert emptied.get_rules() == []


@pytest.mark.parametrize('kwargs, message', [
    (dict(inference='voting'), 'Unknown inference'),
    (dict(inference='mixture', mixture_C=0), 'mixture_C'),
    (dict(mixture_search=True), "needs inference='mixture'"),
    (dict(inference='mixture', mixture_pruning='dominance'), 'Unknown mixture_pruning'),
    (dict(inference='mixture', mixture_prune_threshold=-0.1), 'mixture_prune_threshold'),
])
def test_invalid_options_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        evf.BaseFuzzyRulesClassifier(**kwargs)


def test_mixture_search_rejects_other_objectives(iris):
    X, y = iris
    for kwargs in (dict(algorithm='nsga2'), dict(batch_size=50)):
        model = evf.BaseFuzzyRulesClassifier(nRules=4, nAnts=2, inference='mixture', mixture_search=True, **kwargs)
        with pytest.raises(ValueError, match='mixture_search replaces the built-in objective'):
            model.fit(X, y, n_gen=2, pop_size=6)
    model = evf.BaseFuzzyRulesClassifier(nRules=4, nAnts=2, inference='mixture', mixture_search=True)
    model.customized_loss(lambda *args: 0.0)
    with pytest.raises(ValueError, match='a custom loss'):
        model.fit(X, y, n_gen=2, pop_size=6)


def test_explainable_predict_refuses_the_mixture_and_clone_keeps_its_options(iris):
    X, y = iris
    model = _fit(X, y, inference='mixture', mixture_C=0.3, mixture_non_negative=True)
    with pytest.raises(ValueError, match='mixture_contributions'):
        model.explainable_predict(X)
    copied = clone(model)
    assert copied.get_params()['mixture_C'] == 0.3 and copied.mixture_non_negative and copied.mixture_ is None


# ---------------------------------------------------------------------------------------------------------------
# REG-18: the memo of MixtureObjective.score is keyed by the model, not only by the rule codes.
# ---------------------------------------------------------------------------------------------------------------

def _partition_problem():
    """Data, and the same three-term partitions of its two features placed twice: at the quantiles, and shifted."""
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 1, size=(400, 2))
    y = np.digitize(X[:, 0] + 0.3 * X[:, 1] + 0.1 * rng.normal(size=400), [0.45, 0.85])
    quantile = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    shifted = utils.construct_partitions(X ** 3, fs.FUZZY_SETS.t1, n_partitions=3)
    return X, y, quantile, shifted


def _same_rules_over(variables, weights=(1.0, 1.0, 1.0, 1.0, 1.0), ds_mode=1):
    rule_lists = [[rules.RuleSimple([0, -1], 0)],
                  [rules.RuleSimple([1, -1], 1), rules.RuleSimple([-1, 1], 1)],
                  [rules.RuleSimple([2, -1], 2), rules.RuleSimple([-1, 2], 2)]]
    for rule, weight in zip([rule for rule_list in rule_lists for rule in rule_list], weights):
        rule.weight = weight
    return rules.MasterRuleBase([rules.RuleBaseT1(variables, rule_list) for rule_list in rule_lists], ds_mode=ds_mode)


def _objective(**kwargs):
    return rm.MixtureObjective(1.0, False, 6, **kwargs)


def _score(objective, rule_base, X, y, copy_it=True):
    return objective.score(copy.deepcopy(rule_base) if copy_it else rule_base, X, y, 0.01, 0.0, 0.0)


@pytest.mark.parametrize('pruning', ['mixture', 'winning_rule'])
def test_same_rules_over_different_partitions_get_their_own_score(pruning):
    X, y, quantile, shifted = _partition_problem()
    first, second = _same_rules_over(quantile), _same_rules_over(shifted)
    truth_first = _score(_objective(pruning=pruning), first, X, y)
    truth_second = _score(_objective(pruning=pruning), second, X, y)
    assert truth_first != truth_second, 'the problem must make the partitions matter'

    memoised = _objective(pruning=pruning)
    assert _score(memoised, first, X, y) == truth_first
    assert _score(memoised, second, X, y) == truth_second
    assert len(memoised.cache) == 2 and memoised.fits == 2


def test_the_same_rule_base_scored_twice_is_computed_once():
    X, y, quantile, _ = _partition_problem()
    objective = _objective()
    base = _same_rules_over(quantile)
    first = _score(objective, base, X, y)
    fits = objective.fits
    assert fits == 1
    # Another object, equal in every respect (also over partitions built again from the same data).
    assert _score(objective, _same_rules_over(utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)), X, y) == first
    assert _score(objective, base, X, y) == first
    assert objective.fits == fits and len(objective.cache) == 1


def test_the_memo_key_holds_the_variables_the_rules_read_and_not_the_others():
    X, y, quantile, shifted = _partition_problem()
    key = lambda base, **kwargs: _objective(**kwargs)._memo_key(base, 0.01, 0.0, 0.0)
    read_only_x0 = lambda variables: rules.MasterRuleBase(
        [rules.RuleBaseT1(variables, [rules.RuleSimple([0, -1], 0)]), rules.RuleBaseT1(variables, [rules.RuleSimple([2, -1], 1)])],
        ds_mode=1)
    mixed = [shifted[0], quantile[1]]
    assert key(read_only_x0(quantile)) == key(read_only_x0([quantile[0], shifted[1]])), \
        'a variable no rule reads is not part of the model'
    assert key(read_only_x0(quantile)) != key(read_only_x0([shifted[0], quantile[1]]))
    assert key(_same_rules_over(quantile)) != key(_same_rules_over(mixed))


def test_the_memo_key_holds_the_rule_weights_only_where_the_score_reads_them():
    X, y, quantile, _ = _partition_problem()
    light, heavy = _same_rules_over(quantile, (0.2, 0.5, 0.9, 0.4, 0.7), ds_mode=2), \
        _same_rules_over(quantile, (0.9, 0.5, 0.2, 0.4, 0.1), ds_mode=2)
    key = lambda base, pruning: _objective(pruning=pruning)._memo_key(base, 0.01, 0.0, 0.0)
    assert key(light, 'winning_rule') != key(heavy, 'winning_rule')
    assert key(light, 'mixture') == key(heavy, 'mixture'), 'the mixture route does not read the weights'
    unweighted = lambda weights: _same_rules_over(quantile, weights, ds_mode=1)
    assert key(unweighted((0.2, 0.5, 0.9, 0.4, 0.7)), 'winning_rule') == key(unweighted((0.9, 0.5, 0.2, 0.4, 0.1)), 'winning_rule')


def test_scores_with_other_weights_are_their_own_under_the_winning_rule_route():
    X, y, quantile, _ = _partition_problem()
    light = _same_rules_over(quantile, (0.9, 0.9, 0.9, 0.9, 0.9), ds_mode=2)
    heavy = _same_rules_over(quantile, (0.05, 0.9, 0.05, 0.9, 0.05), ds_mode=2)
    memoised = _objective(pruning='winning_rule')
    for base in (light, heavy):
        assert _score(memoised, base, X, y) == _score(_objective(pruning='winning_rule'), base, X, y)
    assert len(memoised.cache) == 2


def _mixture_fit(X, y, fixed, n_gen=8, pop_size=20, seed=0, **kwargs):
    if fixed:
        kwargs['linguistic_variables'] = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=3)
    model = evf.BaseFuzzyRulesClassifier(nRules=12, nAnts=3, inference='mixture', mixture_search=True, **kwargs)
    return model.fit(X, y, n_gen=n_gen, pop_size=pop_size, patience=None, random_state=seed, record_incumbents=True)


def _fit_data(n=240, d=5):
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(n, d))
    score = X[:, 0] + 0.8 * X[:, 1] * X[:, 2] - 0.6 * X[:, 3] + 0.15 * rng.normal(size=n)
    return X, np.digitize(score, np.quantile(score, [1 / 3, 2 / 3]))


def _audited_fit(fixed, pruning='mixture'):
    """The auditor's check: every score the search receives against a fresh objective without memo."""
    X, y = _fit_data()
    original = rm.MixtureObjective.score
    stats = dict(calls=0, hits=0, wrong=0)

    def checked(self, rule_base, X_, y_, tolerance, alpha=0.0, beta=0.0, precomputed_truth=None):
        twin = copy.deepcopy(rule_base)
        size = len(self.cache)
        value = original(self, rule_base, X_, y_, tolerance, alpha, beta, precomputed_truth)
        fresh = rm.MixtureObjective(self.C, self.non_negative, self.max_conditions, pruning=self.pruning,
                                    threshold=self.threshold)
        truth = original(fresh, twin, X_, y_, tolerance, alpha, beta, precomputed_truth)
        stats['calls'] += 1
        stats['hits'] += len(self.cache) == size
        stats['wrong'] += value != truth
        return value

    rm.MixtureObjective.score = checked
    try:
        _mixture_fit(X, y, fixed, mixture_pruning=pruning)
    finally:
        rm.MixtureObjective.score = original
    return stats


@pytest.mark.parametrize('pruning', ['mixture', 'winning_rule'])
def test_no_memo_hit_is_wrong_with_optimised_partitions(pruning):
    stats = _audited_fit(fixed=False, pruning=pruning)
    assert stats['wrong'] == 0
    # The fit remembers the chromosomes it decoded and does not score a repeated one again, so fewer calls reach `score`.
    assert stats['calls'] > 50 and stats['hits'] > 0, 'the memo must still work'


def test_no_memo_hit_is_wrong_with_fixed_partitions_and_the_memo_is_as_effective_as_the_rule_codes():
    X, y = _fit_data()
    seen, calls = set(), []
    original = rm.MixtureObjective.score

    def recording(self, rule_base, *args, **kwargs):
        calls.append(repr(rm.rule_keys(rule_base)))
        seen.add(calls[-1])
        return original(self, rule_base, *args, **kwargs)

    rm.MixtureObjective.score = recording
    try:
        model = _mixture_fit(X, y, fixed=True, n_gen=8)
    finally:
        rm.MixtureObjective.score = original
    assert len(calls) > len(seen) > 0, 'the population repeats candidates'
    assert model.mixture_ is not None
    assert _audited_fit(fixed=True)['wrong'] == 0


def test_the_fixed_partition_fit_is_the_same_without_any_memo(monkeypatch):
    X, y = _fit_data()
    memoised = _mixture_fit(X, y, fixed=True, seed=3)

    counter = iter(range(10 ** 9))
    monkeypatch.setattr(rm.MixtureObjective, '_memo_key', lambda self, *args: next(counter))
    unmemoised = _mixture_fit(X, y, fixed=True, seed=3)
    np.testing.assert_array_equal(memoised.predict_proba(X), unmemoised.predict_proba(X))
    np.testing.assert_array_equal(memoised.predict(X), unmemoised.predict(X))
    assert memoised.rule_base.print_rules(True, bootstrap_results=False) == \
        unmemoised.rule_base.print_rules(True, bootstrap_results=False)
    np.testing.assert_array_equal(memoised.mixture_.coef_, unmemoised.mixture_.coef_)
    assert len(memoised.search_log_['performance']) == 8
    np.testing.assert_array_equal(memoised.search_log_['performance'], unmemoised.search_log_['performance'])

"""Finalisation of the genetic classifier (what an incumbent or a Pareto-front member goes through after the search
picks it) does less work and gives the same model.

Each test compares with a reference written here from the public pieces: the sequence finalisation used to follow
(the evaluator on a private copy of the data, memberships of every feature, a firing per request), not with the
code under test.
"""
import numpy as np
import pytest

from ex_fuzzy import eval_rules
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules


def _data(n=160, d=6, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.argmax(X[:, :classes] + 0.5 * rng.normal(size=(n, classes)), axis=1)
    return X, y


def _fit(kind=fs.FUZZY_SETS.t1, X=None, y=None, n_gen=6, **options):
    X, y = _data() if X is None else (X, y)
    options.setdefault('nRules', 10)
    options.setdefault('nAnts', 3)
    options.setdefault('n_linguistic_variables', 3)
    model = evf.BaseFuzzyRulesClassifier(fuzzy_type=kind, **options)
    calls = []
    original = evf.BaseFuzzyRulesClassifier._finalized_rule_base

    def recording(self, problem, gene, X_, y_):
        calls.append((problem, np.array(gene), X_, y_))
        return original(self, problem, gene, X_, y_)

    evf.BaseFuzzyRulesClassifier._finalized_rule_base = recording
    try:
        model.fit(X, y, n_gen=n_gen, patience=None, random_state=3, record_incumbents=True, pop_size=20)
    finally:
        evf.BaseFuzzyRulesClassifier._finalized_rule_base = original
    return model, calls, X, y


def _reference(model, problem, gene, X, y):
    """The finalisation sequence before this wave: private copy of X, memberships of every feature, every request
    for the firing answered by the scope only when it names the same array."""
    rule_base = problem._construct_ruleBase(gene, model.fuzzy_type)
    truth = getattr(problem, '_precomputed_truth', None)
    if truth is None and rule_base.get_rules():
        truth = rules.compute_antecedents_memberships(rule_base.antecedents, np.asarray(X))
    evaluation = eval_rules.evalRuleBase(rule_base, np.array(X), y, precomputed_truth=truth)
    with rule_base._firing_cache_scope():
        evaluation.add_rule_weights()
        evaluation.add_classification_metrics()
        rule_base.purge_rules(model.tolerance)
        evaluation.add_full_evaluation()
        rule_base.proba_weights = evf._proba.fit_belief_weights(
            evf._class_beliefs(rule_base.compute_association_degrees(np.asarray(X), truth),
                               rule_base.get_consequents(), model.nclasses_), y)
    return rule_base, evaluation


def _same_float(a, b):
    return type(a) is type(b) and np.float64(a).tobytes() == np.float64(b).tobytes()


def _assert_same_finalization(left_base, left_eval, right_base, right_eval):
    assert left_base.get_consequents() == right_base.get_consequents()
    left_rules, right_rules = left_base.get_rules(), right_base.get_rules()
    assert len(left_rules) == len(right_rules)
    for left, right in zip(left_rules, right_rules):
        np.testing.assert_array_equal(left.antecedents, right.antecedents)
        for name in ('score', 'support', 'confidence', 'accuracy'):
            assert _same_float(getattr(left, name), getattr(right, name)), name
    assert _same_float(left_eval.mcc, right_eval.mcc)
    assert _same_float(left_eval.acc, right_eval.acc)
    np.testing.assert_array_equal(left_base.proba_weights, right_base.proba_weights)


KINDS = [fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2]


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('fixed', [False, True])
def test_every_incumbent_finalizes_to_the_reference(kind, fixed):
    X, y = _data()
    options = {}
    if fixed:
        from ex_fuzzy import utils
        options['linguistic_variables'] = utils.construct_partitions(X, kind, n_partitions=3)
    model, calls, X, y = _fit(kind, X, y, **options)
    assert len(calls) >= 1
    for problem, gene, X_, y_ in calls:
        rule_base, evaluation = model._finalized_rule_base(problem, gene, X_, y_)
        reference_base, reference_eval = _reference(model, problem, gene, X_, y_)
        _assert_same_finalization(rule_base, evaluation, reference_base, reference_eval)


def test_incumbents_share_the_training_data():
    model, _, X, y = _fit()
    assert len(model.incumbents_) >= 2
    assert np.shares_memory(model.eval_performance.X, model.X)
    for entry in model.incumbents_:
        if entry['model'] is not None:
            assert np.shares_memory(entry['model'].eval_performance.X, model.X)


def test_pareto_front_members_share_the_training_data():
    model, _, X, y = _fit(algorithm='nsga2')
    assert len(model.pareto_front_) >= 2
    for entry in model.pareto_front_:
        assert np.shares_memory(entry['evaluation'].X, model.X)


def _count_firings(monkeypatch, kind=fs.FUZZY_SETS.t1, **options):
    model, calls, X, y = _fit(kind, **options)
    problem, gene, X_, y_ = calls[0]
    counted = []
    original = rules.MasterRuleBase._firing_from_truth

    def counting(self, *args, **kwargs):
        counted.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(rules.MasterRuleBase, '_firing_from_truth', counting)
    model._finalized_rule_base(problem, gene, X_, y_)
    return len(counted)


@pytest.mark.parametrize('kind', KINDS)
def test_finalization_fires_the_pruned_rule_base_once_not_twice(monkeypatch, kind):
    # Before pruning, and once for the survivors (the probability weights read the same firing).
    assert _count_firings(monkeypatch, kind) == 2


# ---------------------------------------------------------------------------------------------- searched partitions
def _read_features(rule_base):
    return {ix for rule in rule_base.get_rules() for ix, code in enumerate(rule.antecedents) if code >= 0}


def _count_memberships(monkeypatch):
    counted = []
    original = fs.fuzzyVariable.compute_memberships

    def counting(self, *args, **kwargs):
        counted.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(fs.fuzzyVariable, 'compute_memberships', counting)
    return counted


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('options', [{}, {'rule_format': 'sparse'}, {'ordinal_conditions': True}, {'tolerance': 0.15}])
def test_wide_finalization_fuzzifies_only_the_features_the_rules_read(monkeypatch, kind, options):
    X, y = _data(n=100, d=1000)
    model, calls, X, y = _fit(kind, X, y, n_gen=3, nRules=8, **options)
    counted = _count_memberships(monkeypatch)
    for problem, gene, X_, y_ in calls:
        before = len(counted)
        rule_base, evaluation = model._finalized_rule_base(problem, gene, X_, y_)
        read = _read_features(problem._construct_ruleBase(gene, kind))
        assert 0 < len(read) <= 8 * 3
        assert len(counted) - before == len(read)
        reference_base, reference_eval = _reference(model, problem, gene, X_, y_)
        _assert_same_finalization(rule_base, evaluation, reference_base, reference_eval)


def test_pruning_that_removes_the_only_rules_reading_a_feature_changes_nothing():
    X, y = _data(n=120, d=40)
    model, calls, X, y = _fit(fs.FUZZY_SETS.t1, X, y, n_gen=4, nRules=12, tolerance=0.2)
    shrunk = 0
    for problem, gene, X_, y_ in calls:
        rule_base, evaluation = model._finalized_rule_base(problem, gene, X_, y_)
        before = _read_features(problem._construct_ruleBase(gene, model.fuzzy_type))
        shrunk += len(_read_features(rule_base)) < len(before)
        reference_base, reference_eval = _reference(model, problem, gene, X_, y_)
        _assert_same_finalization(rule_base, evaluation, reference_base, reference_eval)
    assert shrunk > 0


def test_a_tolerance_that_prunes_every_rule_still_finalizes():
    X, y = _data(n=100, d=30)
    model, calls, X, y = _fit(fs.FUZZY_SETS.t1, X, y, n_gen=3, nRules=8, tolerance=1.1)
    problem, gene, X_, y_ = calls[0]
    rule_base, evaluation = model._finalized_rule_base(problem, gene, X_, y_)
    assert not rule_base.get_rules()
    reference_base, reference_eval = _reference(model, problem, gene, X_, y_)
    assert not reference_base.get_rules()
    assert _same_float(evaluation.mcc, reference_eval.mcc)


# ------------------------------------------------------------------------------------------------ rule weights
def _random_rule_base(kind, seed, n=300, d=6, fixed=True):
    from ex_fuzzy import utils
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.argmax(X[:, :3] + 0.7 * rng.normal(size=(n, 3)), axis=1)
    partitions = utils.construct_partitions(X, kind, n_partitions=3) if fixed else None
    problem = evf.FitRuleBase(X, y, int(rng.integers(2, 25)), int(rng.integers(1, 4)), 3,
                              linguistic_variables=partitions, n_linguistic_variables=3, fuzzy_type=kind)
    gene = rng.integers(np.asarray(problem.xl).astype(int), np.asarray(problem.xu).astype(int) + 1)
    rule_base = problem._construct_ruleBase(gene, kind)
    truth = problem._precomputed_truth
    if truth is None:
        truth = rules.compute_antecedents_memberships(rule_base.antecedents, X)
    return rule_base, X, y, truth


def _count_calls(monkeypatch, owner, name):
    counted = []
    original = getattr(owner, name)

    def counting(self, *args, **kwargs):
        counted.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(owner, name, counting)
    return counted


@pytest.mark.parametrize('kind', KINDS)
def test_rule_weights_reduce_support_and_confidence_once_and_score_as_dominance_scores(monkeypatch, kind):
    for seed in range(12):
        rule_base, X, y, truth = _random_rule_base(kind, seed)
        if not rule_base.get_rules():
            continue
        evaluation = eval_rules.evalRuleBase(rule_base, X, y, precomputed_truth=truth)
        supports = _count_calls(monkeypatch, eval_rules.evalRuleBase, 'compute_pattern_support')
        confidences = _count_calls(monkeypatch, eval_rules.evalRuleBase, 'compute_pattern_confidence')
        evaluation.add_rule_weights()
        assert len(supports) == len(confidences) == 1
        dominance = evaluation.dominance_scores()
        for index, rule in enumerate(rule_base.get_rules()):
            assert np.float64(rule.score).tobytes() == np.float64(dominance[index]).tobytes()
        monkeypatch.undo()


@pytest.mark.parametrize('kind', KINDS)
def test_classification_eval_computes_weights_unless_told_they_are_done(monkeypatch, kind):
    rule_base, X, y, truth = _random_rule_base(kind, 3)
    evaluation = eval_rules.evalRuleBase(rule_base, X, y, precomputed_truth=truth)
    calls = _count_calls(monkeypatch, eval_rules.evalRuleBase, 'add_rule_weights')
    alone = evaluation.classification_eval()          # public, called alone (utils.mcc_loss): computes its own
    assert len(calls) == 1
    again = evaluation.classification_eval(weights_done=True)
    assert len(calls) == 1
    assert alone == again


@pytest.mark.parametrize('kind', KINDS)
def test_full_evaluation_computes_the_weights_once(monkeypatch, kind):
    rule_base, X, y, truth = _random_rule_base(kind, 5)
    evaluation = eval_rules.evalRuleBase(rule_base, X, y, precomputed_truth=truth)
    supports = _count_calls(monkeypatch, eval_rules.evalRuleBase, 'compute_pattern_support')
    evaluation.add_full_evaluation()
    assert len(supports) == 1
    evaluation.add_full_evaluation(weights_done=True)
    assert len(supports) == 1


@pytest.mark.parametrize('kind', KINDS)
def test_a_finalization_reduces_support_once_for_type_1_and_twice_for_type_2(monkeypatch, kind):
    model, calls, X, y = _fit(kind)
    problem, gene, X_, y_ = calls[0]
    supports = _count_calls(monkeypatch, eval_rules.evalRuleBase, 'compute_pattern_support')
    model._finalized_rule_base(problem, gene, X_, y_)
    assert len(supports) == (1 if kind == fs.FUZZY_SETS.t1 else 2)


def test_type_1_survivors_keep_the_weights_they_had_before_pruning():
    # The finalization does not compute them again; this is the property it relies on.
    kind, compared, pruned = fs.FUZZY_SETS.t1, 0, 0
    for seed in range(200):
        rule_base, X, y, truth = _random_rule_base(kind, 1000 + seed, n=int(np.random.default_rng(seed).choice(
            [37, 300, 1001])), d=int(np.random.default_rng(seed).integers(3, 12)), fixed=bool(seed % 2))
        if not rule_base.get_rules():
            continue
        evaluation = eval_rules.evalRuleBase(rule_base, X, y, precomputed_truth=truth)
        with rule_base._firing_cache_scope():
            evaluation.add_rule_weights()
            evaluation.add_classification_metrics()
            before = {id(rule): (rule.score, rule.support, rule.confidence) for rule in rule_base.get_rules()}
            rule_base.purge_rules(0.02)
            survivors = rule_base.get_rules()
            pruned += len(survivors) < len(before)
            evaluation.add_rule_weights()
        for rule in survivors:
            compared += 1
            for old, new in zip(before[id(rule)], (rule.score, rule.support, rule.confidence)):
                assert np.float64(old).tobytes() == np.float64(new).tobytes()
    assert compared > 100 and pruned > 20


# ------------------------------------------------------------------------------------------- per-rule accuracy
def _accuracies_with_scikit_learn(evaluation, rule_base, X, labels):
    """What ``add_classification_metrics`` computed one rule at a time, with scikit-learn, before it counted."""
    from sklearn.metrics import accuracy_score
    winners, _ = rule_base._winning_rules(X, precomputed_truth=evaluation.precomputed_truth)
    preds = rule_base.winning_rule_predict(X, precomputed_truth=evaluation.precomputed_truth)
    names = rule_base.get_consequents_names()
    if isinstance(labels[0], str):
        preds = np.array([str(names[int(p)]) if p != -1 else 'Unknown' for p in preds])
    out = []
    for index in range(len(rule_base.get_rules())):
        mine = winners == index
        out.append(float(accuracy_score(labels[mine], preds[mine])) if mine.sum() else 0.0)
    return out


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('strings', [False, True])
@pytest.mark.parametrize('unknown', [False, True])
@pytest.mark.parametrize('absent_class', [False, True])
def test_per_rule_accuracy_equals_the_scikit_learn_one(kind, strings, unknown, absent_class):
    from ex_fuzzy import utils
    checked = never_win = unwon_samples = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(150, 5))
        y = np.argmax(X[:, :3] + 0.7 * rng.normal(size=(150, 3)), axis=1)
        if absent_class:
            y = np.where(y == 2, 0, y)
        problem = evf.FitRuleBase(X, y, int(rng.integers(2, 20)), 2, 3,
                                  linguistic_variables=utils.construct_partitions(X, kind, n_partitions=3),
                                  fuzzy_type=kind, allow_unknown=unknown)
        rule_base = problem._construct_ruleBase(
            rng.integers(np.asarray(problem.xl).astype(int), np.asarray(problem.xu).astype(int) + 1), kind)
        if not rule_base.get_rules():
            continue
        labels = y
        if strings:
            rule_base.rename_cons(['alpha', 'beta', 'gamma'])
            labels = np.asarray(['alpha', 'beta', 'gamma'])[y]
        evaluation = eval_rules.evalRuleBase(rule_base, X, labels, precomputed_truth=problem._precomputed_truth)
        evaluation.add_rule_weights()
        evaluation.add_classification_metrics()
        expected = _accuracies_with_scikit_learn(evaluation, rule_base, X, evaluation.y)
        actual = [rule.accuracy for rule in rule_base.get_rules()]
        assert all(type(value) is float for value in actual)
        assert [np.float64(a).tobytes() for a in actual] == [np.float64(b).tobytes() for b in expected]
        winners = rule_base._winning_rules(X, precomputed_truth=problem._precomputed_truth)[0]
        never_win += sum(1 for index in range(len(actual)) if not (winners == index).any())
        unwon_samples += int((winners == -1).sum())
        checked += 1
    assert checked > 3


def test_the_unwon_samples_and_the_rules_that_never_win_are_exercised():
    # Rule bases where some rule wins nothing and some samples fire no rule: accuracy 0.0, and -1 counts for none.
    from ex_fuzzy import utils
    found = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(120, 4))
        y = (X[:, 0] > 0).astype(int)
        problem = evf.FitRuleBase(X, y, 25, 2, 2, linguistic_variables=utils.construct_partitions(
            X, fs.FUZZY_SETS.t1, n_partitions=3), allow_unknown=True)
        rule_base = problem._construct_ruleBase(
            rng.integers(np.asarray(problem.xl).astype(int), np.asarray(problem.xu).astype(int) + 1), fs.FUZZY_SETS.t1)
        if not rule_base.get_rules():
            continue
        evaluation = eval_rules.evalRuleBase(rule_base, X, y, precomputed_truth=problem._precomputed_truth)
        evaluation.add_rule_weights()
        evaluation.add_classification_metrics()
        winners = rule_base._winning_rules(X, precomputed_truth=problem._precomputed_truth)[0]
        silent = [index for index in range(len(rule_base.get_rules())) if not (winners == index).any()]
        if silent and (winners == -1).any():
            found += 1
            assert all(rule_base.get_rules()[index].accuracy == 0.0 for index in silent)
            assert [rule.accuracy for rule in rule_base.get_rules()] == _accuracies_with_scikit_learn(
                evaluation, rule_base, X, y)
    assert found > 0


@pytest.mark.parametrize('kind', KINDS)
def test_a_full_evaluation_finds_the_winners_once(monkeypatch, kind):
    rule_base, X, y, truth = _random_rule_base(kind, 7)
    evaluation = eval_rules.evalRuleBase(rule_base, X, y, precomputed_truth=truth)
    winners = _count_calls(monkeypatch, rules.MasterRuleBase, '_winning_rules')
    accuracy = []
    import sklearn.metrics as sk_metrics  # the evaluator imports it where it scores
    original = sk_metrics.accuracy_score
    monkeypatch.setattr(sk_metrics, 'accuracy_score', lambda *a, **k: accuracy.append(1) or original(*a, **k))
    evaluation.add_full_evaluation()
    assert len(winners) == 1
    assert len(accuracy) == 1                       # the global one: none per rule
    del winners[:]
    evaluation.add_classification_metrics()
    assert len(winners) == 1


@pytest.mark.parametrize('kind', KINDS)
def test_a_finalization_finds_the_winners_twice_and_asks_scikit_learn_for_one_accuracy(monkeypatch, kind):
    model, calls, X, y = _fit(kind)
    problem, gene, X_, y_ = calls[0]
    winners = _count_calls(monkeypatch, rules.MasterRuleBase, '_winning_rules')
    accuracy = []
    import sklearn.metrics as sk_metrics  # the evaluator imports it where it scores
    original = sk_metrics.accuracy_score
    monkeypatch.setattr(sk_metrics, 'accuracy_score', lambda *a, **k: accuracy.append(1) or original(*a, **k))
    model._finalized_rule_base(problem, gene, X_, y_)
    assert len(winners) == 2 and len(accuracy) == 1


@pytest.mark.parametrize('kind', KINDS)
def test_a_full_evaluation_scores_the_classes_its_winning_rules_predict(kind):
    # The global metrics take the winners found for the per-rule accuracies: they must score the winners' classes,
    # as scikit-learn scores the predictions of the rule base, and not the winners' rule positions.
    from sklearn.metrics import accuracy_score, matthews_corrcoef
    checked = 0
    for seed in range(10):
        rule_base, X, y, truth = _random_rule_base(kind, 40 + seed)
        if len(rule_base.get_rules()) < 2:
            continue
        evaluation = eval_rules.evalRuleBase(rule_base, X, y, precomputed_truth=truth)
        evaluation.add_full_evaluation()
        predicted = rule_base.winning_rule_predict(X, precomputed_truth=truth)
        assert _same_float(evaluation.mcc, matthews_corrcoef(y, predicted))
        assert _same_float(evaluation.acc, accuracy_score(y, predicted))
        checked += 1
    assert checked > 5


def test_a_type_1_rule_left_alone_keeps_its_weights_above_numpys_buffer():
    # Among other rules a rule's firing column is a strided view; alone it is contiguous. Its support, confidence and
    # score must not depend on that, also for more samples than NumPy's 8,192-element buffer (a Type-2 (n, 2) view
    # does depend on it, which is why Type-2 survivors are weighted again).
    compared = 0
    for seed in range(6):
        rule_base, X, y, truth = _random_rule_base(fs.FUZZY_SETS.t1, 70 + seed, n=8193 + 2 * seed, d=5)
        if len(rule_base.get_rules()) < 2:
            continue
        evaluation = eval_rules.evalRuleBase(rule_base, X, y, precomputed_truth=truth)
        evaluation.add_rule_weights()
        kept = rule_base.get_rules()[len(rule_base.get_rules()) // 2]
        before = [np.float64(getattr(kept, name)).tobytes() for name in ('score', 'support', 'confidence')]
        for base in rule_base.rule_bases:
            base.remove_rules([index for index, rule in enumerate(base.rules) if rule is not kept])
        assert len(rule_base.get_rules()) == 1 and rule_base.get_rules()[0] is kept
        evaluation.add_rule_weights()
        assert [np.float64(getattr(kept, name)).tobytes() for name in ('score', 'support', 'confidence')] == before
        compared += 1
    assert compared >= 3

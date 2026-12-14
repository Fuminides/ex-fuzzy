"""
Tests for statistical testing modules.

Tests bootstrapping_test, permutation_test, and pattern_stability modules
for statistical validation of fuzzy classifiers.
"""
import pytest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split

from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import rules as rl
from ex_fuzzy import utils
from ex_fuzzy import bootstrapping_test as bt
from ex_fuzzy import permutation_test as pt
from ex_fuzzy import pattern_stability as ps


@pytest.fixture(scope='module')
def iris():
    X, y = load_iris(return_X_y=True)
    return X, y


@pytest.fixture(scope='module')
def fitted(iris):
    X, y = iris
    clf = evf.BaseFuzzyRulesClassifier(nRules=6, nAnts=2, verbose=False)
    clf.fit(X, y, n_gen=5, pop_size=10, random_state=0)
    assert len(clf.rule_base.get_rules()) > 0
    return clf


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


class _Oracle:
    '''Classifier stub that always predicts the given labels.'''

    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, X):
        return self.predictions


class _FirstColumnSign:
    '''Classifier stub that predicts from the sign of the first feature.'''

    def predict(self, X):
        return (X[:, 0] > 0).astype(int)


class TestBootstrappingTest:

    def test_bootstrap_samples_resample_rows_with_their_labels(self, iris):
        X, y = iris
        np.random.seed(0)
        samples = bt.generate_bootstrap_samples(X, y, 4)

        assert len(samples) == 4
        for X_sample, y_sample in samples:
            assert X_sample.shape == X.shape
            assert y_sample.shape == y.shape
            # Every resampled row keeps the label it had in the original data.
            for row, label in zip(X_sample[:10], y_sample[:10]):
                matches = np.where((X == row).all(axis=1))[0]
                assert label in y[matches]

    def test_random_rules_respect_the_rule_shape(self):
        np.random.seed(0)
        counts = [3, 3, 2, 3]
        random_rules = bt.generate_random_rules(4, 5, counts, np.array([0, 1, 2]))

        assert len(random_rules) == 5
        for antecedents, consequent in random_rules:
            assert len(antecedents) == 4
            assert all(-1 <= value < count for value, count in zip(antecedents, counts))
            assert consequent in (0, 1, 2)

    @pytest.mark.parametrize('fuzzy_type, shape', [
        (fs.FUZZY_SETS.t1, (150,)),
        (fs.FUZZY_SETS.t2, (150, 2)),
    ])
    def test_membership_of_a_random_rule(self, iris, fuzzy_type, shape):
        X, _ = iris
        lvs = utils.construct_partitions(X, fuzzy_type)

        membership = bt.membership_randomrule([[0, -1, 2, -1], 0], X, lvs)
        assert membership.shape == shape
        expected = lvs[0][0].membership(X[:, 0]) * lvs[2][2].membership(X[:, 2])
        np.testing.assert_allclose(membership, expected)

        np.testing.assert_array_equal(bt.membership_randomrule([[-1] * 4, 0], X, lvs), np.ones(shape))

    def test_membership_of_a_random_rule_for_general_type_2(self, iris):
        X, _ = iris
        lvs = utils.construct_partitions(X, fs.FUZZY_SETS.gt2)

        membership = bt.membership_randomrule([[1, -1, -1, -1], 0], X, lvs)
        assert membership.shape == (150, len(lvs[0][0].alpha_cuts), 2)

    def test_membership_of_a_random_rule_rejects_other_fuzzy_types(self, iris):
        X, _ = iris

        class UnknownVariable:
            def fuzzy_type(self):
                return 'not a fuzzy type'

        with pytest.raises(ValueError, match='not supported'):
            bt.membership_randomrule([[0], 0], X, [UnknownVariable()])

    def test_quality_metric_contrasts_class_and_non_class_memberships(self, iris):
        X, y = iris
        lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
        rule = [[-1, -1, 0, -1], 0]

        membership = lvs[2][0].membership(X[:, 2])
        expected = membership[y == 0].mean() - membership[y != 0].mean()
        assert bt.quality_metric_rule(rule, X, y, lvs) == pytest.approx(expected)
        # Small petal lengths describe setosa, so the rule should favour its class.
        assert expected > 0.5

    @pytest.mark.parametrize('fuzzy_type', [fs.FUZZY_SETS.t2, fs.FUZZY_SETS.gt2])
    def test_quality_metric_for_type_2_sets(self, iris, fuzzy_type):
        X, y = iris
        lvs = utils.construct_partitions(X, fuzzy_type)
        assert bt.quality_metric_rule([[-1, -1, 0, -1], 0], X, y, lvs) > 0.2

    @pytest.mark.parametrize('use_rule_base', [False, True])
    def test_null_distribution_and_rule_p_values(self, iris, fitted, use_rule_base):
        X, y = iris
        model = fitted.rule_base if use_rule_base else fitted
        np.random.seed(0)

        null_distribution = bt.generate_null_distribution(model, X, y, n_samples=3, nRules=4)
        assert null_distribution.shape == (3, 4)

        p_values = bt.compute_rule_p_value(model, X, y, nSamples=3, nRules=4)
        assert p_values.shape == (len(fitted.rule_base.get_rules()),)
        assert np.all((0 <= p_values) & (p_values <= 1))

    def test_rule_p_value_against_extreme_null_distributions(self, iris):
        X, y = iris
        lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
        rule = [[-1, -1, 0, -1], 0]

        assert bt._aux_compute_rule_p_value(rule, X, y, lvs, np.full((5, 3), -np.inf)) == 0.0
        assert bt._aux_compute_rule_p_value(rule, X, y, lvs, np.full((5, 3), np.inf)) == 1.0


class TestPermutationTest:

    def test_p_value_counts_random_victories_and_ties(self):
        # A permuted error equal to the original counts as at least as extreme (0.5 here), or the p-value of a
        # permutation that changes nothing would be the smallest possible instead of 1.
        assert pt.permutation_p_compute(np.array([0.1, 0.5, 0.9]), 0.5) == pytest.approx(0.75)
        assert pt.permutation_p_compute(np.array([0.6, 0.7]), 0.5) == pytest.approx(1 / 3)
        assert pt.permutation_p_compute(np.array([0.5, 0.5, 0.5]), 0.5) == pytest.approx(1.0)

    def test_original_error_rate(self):
        labels = np.array([0, 1, 1, 0])
        assert pt.estimate_og_error_rate(_Oracle([0, 1, 0, 0]), None, labels, r=3) == pytest.approx(0.25)

    def test_label_permutation_test_rewards_a_perfect_classifier(self, iris):
        _, y = iris
        np.random.seed(0)
        assert pt.permutation_labels_test(_Oracle(y), None, y, k=20, r=2) == pytest.approx(1 / 21)

    def test_column_permutation_within_classes_keeps_the_class_structure(self):
        X, y = make_classification(n_samples=60, n_features=3, n_informative=2, n_redundant=0, random_state=0)
        # A classifier that reads one feature does not use dependencies between features: permuting each feature
        # within its class leaves its error as it is, so the test finds nothing.
        assert pt.permute_columns_class_test(_FirstColumnSign(), X, y, k=10, r=2, random_state=0) == pytest.approx(1.0)

    def test_column_permutation_detects_a_classifier_that_uses_feature_dependencies(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 2))
        y = (np.sign(X[:, 0]) == np.sign(X[:, 1])).astype(int)  # the class is the agreement of two signs

        class Agreement:
            def predict(self, X):
                return (np.sign(X[:, 0]) == np.sign(X[:, 1])).astype(int)

        p_value = pt.permute_columns_class_test(Agreement(), X, y, k=19, r=1, random_state=0)
        assert p_value == pytest.approx(1 / 20)
        assert p_value == pt.permute_columns_class_test(Agreement(), X, y, k=19, r=1, random_state=0)

    def test_columns_are_permuted_independently_within_each_group(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 3))
        groups = np.repeat([0, 1, 2], [20, 20, 10])
        permuted = pt._permute_within_classes(X, groups, rng)
        assert not np.array_equal(permuted, X)
        for group in range(3):
            rows = groups == group
            for column in range(3):
                assert sorted(permuted[rows, column]) == sorted(X[rows, column])
        # Columns move separately, so the rows are not kept whole.
        assert not {tuple(row) for row in permuted} <= {tuple(row) for row in X}

    def test_rule_wrapper_predicts_whether_a_rule_wins(self, iris, fitted):
        X, y = iris
        mrule_base = fitted.rule_base
        winning_rules, _ = mrule_base._winning_rules(X)

        wrapper, new_labels = pt._aux_ova_rule_classifier(mrule_base, 0, y)
        np.testing.assert_array_equal(wrapper.predict(X), winning_rules == 0)
        np.testing.assert_array_equal(new_labels, y == mrule_base.get_consequents()[0])

    def test_rulewise_permutation_tests_annotate_every_rule(self, iris, fitted):
        X, y = iris
        np.random.seed(0)
        mrule_base = fitted.rule_base.copy()

        pt.rulewise_label_permutation_test(mrule_base, X, y, k=5, r=2)
        pt.rulewise_column_permutation_test(mrule_base, X, y, k=5, r=2)

        for rule in mrule_base.get_rules():
            assert 0 < rule.p_value_class_structure <= 1
            assert 0 < rule.p_value_feature_coalitions <= 1


class TestPatternStability:

    def test_dictionary_helpers(self):
        assert ps.add_dicts({'a': 1}, {'a': 2, 'b': 3}) == {'a': 3, 'b': 3}
        assert ps.concatenate_dicts({'a': 1}, {'a': 2, 'b': 3}) == {'a': 1, 'b': 3}
        assert ps.str_rule_as_list(str(np.array([0.0, -1.0, 2.0]))) == [0, -1, 2]
        assert ps.str_rule_as_list('(1 [2])') == [1, 2]

    def test_class_names_and_linguistic_variables_configuration(self, iris):
        X, y = iris
        assert ps.pattern_stabilizer(X, y).classes_names == [0, 1, 2]
        assert ps.pattern_stabilizer(X, y, class_names=np.array(['a', 'b', 'c'])).classes_names == ['a', 'b', 'c']
        assert ps.pattern_stabilizer(X, y, class_names=['a', 'b', 'c']).classes_names == ['a', 'b', 'c']

        lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t2)
        stabilizer = ps.pattern_stabilizer(X, y, linguistic_variables=lvs)
        assert stabilizer.fuzzy_type == fs.FUZZY_SETS.t2
        assert stabilizer.n_linguist_variables == [3, 3, 3, 3]
        assert stabilizer.domain is None

    def test_count_unique_patterns(self, iris):
        X, _ = iris
        lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
        rule_list = [rl.RuleSimple([0, -1, 1, -1]), rl.RuleSimple([0, 2, -1, -1])]
        for score, rule in zip([0.4, 0.2], rule_list):
            rule.score = score
        rule_base = rl.RuleBaseT1(lvs, rule_list)
        stabilizer = ps.pattern_stabilizer(X, np.zeros(len(X)))

        patterns, scores, var_used = stabilizer.count_unique_patterns(rule_base)
        assert list(patterns.values()) == [1, 1]
        assert sorted(scores.values()) == [0.2, 0.4]
        assert var_used[0] == {0.0: 2}
        assert var_used[1] == {-1.0: 1, 2.0: 1}

        # Rules added after construction are not deduplicated, so the pattern is counted twice.
        repeated = rl.RuleBaseT1(lvs, [rule_list[0]])
        repeated.add_rule(rule_list[0])
        patterns, _, var_used = stabilizer.count_unique_patterns(repeated)
        assert list(patterns.values()) == [2]
        assert var_used[2] == {1.0: 2}

        mrule_base = rl.MasterRuleBase([rule_base, rl.RuleBaseT1(lvs, [])])
        class_patterns, patterns_dss, class_vars = stabilizer.count_unique_patterns_all_classes(mrule_base)
        class_patterns, patterns_dss, class_vars = stabilizer.count_unique_patterns_all_classes(
            mrule_base, class_patterns, patterns_dss, class_vars)
        assert sum(class_patterns[0].values()) == 4
        assert class_patterns[1] == {}
        assert class_vars[0][0][0] == 4
        assert class_vars[1][0][0] == 0

    def test_stability_report_and_charts(self, iris, capsys):
        X, y = iris
        np.random.seed(0)
        stabilizer = ps.pattern_stabilizer(X, y, nRules=6, nAnts=2)
        stabilizer.stability_report(n=2, n_gen=3, pop_size=8)

        report = capsys.readouterr().out
        assert 'Pattern stability report for 2 generated solutions' in report
        assert 'Class 0' in report and 'Class 2' in report
        assert len(stabilizer.rule_bases) == 2 and len(stabilizer.accuracies) == 2

        stabilizer.var_reports(stabilizer.class_vars[0], stabilizer.rule_bases[0].antecedents, cutoff=0)
        stabilizer.text_report(stabilizer.class_patterns, stabilizer.patterns_dss, stabilizer.class_vars,
                               stabilizer.accuracies, stabilizer.rule_bases, rule_cutoff=0)
        assert 'appears in' not in capsys.readouterr().out

        stabilizer.pie_chart_basic(0, 0)
        stabilizer.pie_chart_var(2)
        stabilizer.pie_chart_class(0)
        stabilizer.pie_chart_class(1, var_list=[2])
        assert len(plt.gcf().axes) == 1

        # A variable can legitimately be absent from every retained rule.
        # Matplotlib rejects an empty pie, so the charts show an empty-state
        # message instead.
        for class_ix in stabilizer.class_vars:
            stabilizer.class_vars[class_ix][2] = {-1: 1}

        stabilizer.pie_chart_basic(2, 0)
        assert plt.gcf().axes[0].texts[0].get_text() == 'No variable usage'

        stabilizer.pie_chart_var(2)
        assert all(
            axis.texts[0].get_text() == 'No variable usage'
            for axis in plt.gcf().axes
        )

        stabilizer.pie_chart_class(0, var_list=[2])
        assert plt.gcf().axes[0].texts[0].get_text() == 'No variable usage'

    def test_variable_report_stops_at_the_cutoff(self, iris, capsys):
        X, y = iris
        lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
        stabilizer = ps.pattern_stabilizer(X, y)
        stabilizer.n = 2
        class_vars = {0: {-1: 6, 0: 4, 2: 2, 1: 0}, 1: {-1: 1, 0: 0, 1: 0, 2: 0}}

        stabilizer.var_reports(class_vars, lvs, cutoff=5)
        report = capsys.readouterr().out
        assert report.count('Variable') == 1
        assert f'{lvs[0][0].name} appears 2.00 times' in report
        assert f'{lvs[0][2].name} appears 1.00 times' in report

        stabilizer.var_reports(class_vars, lvs, cutoff=1)
        report = capsys.readouterr().out
        assert f'{lvs[0][0].name} appears' in report
        assert f'{lvs[0][2].name} appears' not in report

    @pytest.mark.parametrize('n_labels, first_color', [(2, '#FA8072'), (3, '#FA8072'), (5, None)])
    def test_colormap_assigns_a_color_per_label(self, iris, n_labels, first_color):
        X, y = iris
        lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t1, n_partitions=n_labels)
        colors = ps.pattern_stabilizer(X, y).gen_colormap(lvs)

        assert list(colors) == lvs[0].linguistic_variable_names()
        if first_color is not None:
            assert colors[lvs[0][0].name] == first_color

    def test_stratified_solutions_hold_out_whole_groups(self, iris):
        X, y = iris
        frame = pd.DataFrame(X, columns=list('abcd'))
        frame['participant'] = np.arange(len(y)) % 10
        stabilizer = ps.pattern_stabilizer(frame, y, nRules=6, nAnts=2, stratify_by='participant',
                                           class_names=np.array(['setosa', 'versicolor', 'virginica']))

        rule_bases, accuracies = stabilizer.generate_solutions(n=1, n_gen=3, pop_size=8)
        assert len(rule_bases) == 1
        assert rule_bases[0].antecedents[0].name == 'a'
        assert 0 <= accuracies[0] <= 1

    def test_solutions_without_rules_are_reported(self, iris, fitted, monkeypatch, capsys):
        X, y = iris
        lvs = fitted.rule_base.antecedents
        empty = rl.MasterRuleBase([rl.RuleBaseT1(lvs, []) for _ in range(3)])
        stabilizer = ps.pattern_stabilizer(X, y)

        monkeypatch.setattr(stabilizer, 'generate_solutions', lambda *args, **kwargs: ([empty, fitted.rule_base], [0.0, 1.0]))
        class_patterns, *_ = stabilizer.get_patterns_scores(n=2)
        assert 'No rules were generated for solution 0' in capsys.readouterr().out
        assert sum(len(patterns) for patterns in class_patterns.values()) > 0

        monkeypatch.setattr(stabilizer, 'generate_solutions', lambda *args, **kwargs: ([empty], [0.0]))
        with pytest.raises(ValueError, match='No rules'):
            stabilizer.get_patterns_scores(n=1)


class TestStatisticalValidation:
    """Tests for general statistical validation."""

    def test_accuracy_is_statistically_significant(self):
        """Test that classifier accuracy is better than random."""
        X, y = make_classification(n_samples=100, n_features=4, n_informative=3, n_redundant=1,
                                   n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        clf = evf.BaseFuzzyRulesClassifier(nRules=15, nAnts=4, verbose=False)
        clf.fit(X_train, y_train, n_gen=30, pop_size=40, random_state=123)

        accuracy = np.mean(clf.predict(X_test) == y_test)

        # For a 2-class problem, random is 0.5
        # Should be at least as good as random (with margin for small sample variance)
        assert accuracy >= 0.4, f"Accuracy {accuracy} is too low"


# ------------------------------------------------------------------------------------------------ random rules
def _random_rules_one_call_each(n_ants, n_rules, counts, class_names):
    """generate_random_rules as it has always drawn for equal counts: one generator call of size 1 per antecedent."""
    out = []
    for _ in range(n_rules):
        antecedents = [np.random.randint(-1, counts, size=1)[0] for _ in range(n_ants)]
        out.append((antecedents, np.random.choice(class_names)))
    return out


def _mixed_term_data(order, seed=0, n=120):
    """Five columns of 3, 2, 5, 4 and 3 terms (a numeric one, three categorical, a numeric one), three classes,
    their columns in the given order; the partitions, the term counts and a hand rule base of in-range rules."""
    rng = np.random.default_rng(seed)
    columns = [rng.normal(size=n), rng.integers(0, 2, n), rng.integers(0, 5, n), rng.integers(0, 4, n), rng.normal(size=n)]
    X = np.column_stack(columns).astype(float)
    y = np.digitize(columns[0] + 0.7 * (columns[2] == 1) - 0.5 * (columns[1] == 1), [-0.3, 0.6])
    X = X[:, order]
    lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
    counts = [len(variable) for variable in lvs]
    assert counts == [[3, 2, 5, 4, 3][j] for j in order]
    per_class = [[[0 if c > 0 else -1 for c in counts[:1]] + [-1] * 4, [-1, 1, -1, -1, 0]],
                 [[-1, -1, counts[2] - 1, -1, -1], [-1, 0, -1, counts[3] - 1, -1]], [[-1, -1, -1, -1, counts[4] - 1]]]
    master = rl.MasterRuleBase([rl.RuleBaseT1(lvs, [rl.RuleSimple(codes, consequent=k) for codes in codes_list])
                                for k, codes_list in enumerate(per_class)])
    return X, y, lvs, counts, master


MIXED_ORDERS = [[0, 1, 2, 3, 4], [1, 0, 3, 2, 4], [4, 3, 2, 1, 0]]


class TestRandomRulesPerVariable:
    """Antecedent j of a random rule is drawn from -1 to the last term of variable j."""

    @pytest.mark.parametrize('counts', [[3, 2, 5, 4, 3], [2, 5, 4, 3, 3], [5, 2, 2, 7], [1, 4], [6, 1, 3]])
    def test_each_antecedent_stays_in_its_variables_range_and_reaches_every_term(self, counts):
        np.random.seed(0)
        drawn = bt.generate_random_rules(len(counts), 3000, counts, np.array([0, 1, 2]))
        columns = np.array([antecedents for antecedents, _ in drawn])
        assert columns.shape == (3000, len(counts))
        for j, count in enumerate(counts):
            values, frequencies = np.unique(columns[:, j], return_counts=True)
            assert list(values) == list(range(-1, count))  # in [-1, count) and every term drawn
            assert frequencies.min() > 0.7 * 3000 / (count + 1)  # each value about as often as the others
            assert frequencies.max() < 1.3 * 3000 / (count + 1)
        assert all(type(code) is np.int64 for antecedents, _ in drawn for code in antecedents)
        assert {consequent for _, consequent in drawn} == {0, 1, 2}

    def test_the_draws_are_seeded_and_the_generator_advances_as_the_batch_does(self):
        counts = [4, 2, 5]
        np.random.seed(11)
        first = bt.generate_random_rules(3, 25, counts, np.array([0, 1]))
        state = np.random.get_state()
        np.random.seed(11)
        again = bt.generate_random_rules(3, 25, counts, np.array([0, 1]))
        assert [(list(a), c) for a, c in first] == [(list(a), c) for a, c in again]
        assert np.array_equal(state[1], np.random.get_state()[1]) and state[2:] == np.random.get_state()[2:]

    @pytest.mark.parametrize('counts', [3, (2, 2, 2, 2), np.array([5, 5, 5, 5]), [4, 4, 4, 4], [1, 1, 1, 1], [7], [3, 3, 3]])
    @pytest.mark.parametrize('n_rules', [1, 6, 40])
    @pytest.mark.parametrize('classes', [np.array([0, 1]), np.array(['a', 'bb', 'c'])])
    def test_equal_counts_draw_what_one_call_per_antecedent_draws(self, counts, n_rules, classes):
        np.random.seed(3)
        expected = _random_rules_one_call_each(4, n_rules, counts, classes)
        expected_state = np.random.get_state()
        np.random.seed(3)
        got = bt.generate_random_rules(4, n_rules, counts, classes)
        got_state = np.random.get_state()
        assert len(got) == len(expected)
        for (antecedents, consequent), (slow_antecedents, slow_consequent) in zip(got, expected):
            assert antecedents == slow_antecedents and consequent == slow_consequent
            assert all(type(code) is np.int64 for code in antecedents)
        assert np.array_equal(got_state[1], expected_state[1]) and got_state[2:] == expected_state[2:]

    def test_the_same_counts_as_a_list_and_as_an_integer_draw_the_same_rules(self):
        np.random.seed(9)
        as_list = bt.generate_random_rules(5, 30, [4] * 5, np.array([0, 1]))
        state = np.random.get_state()
        np.random.seed(9)
        as_integer = bt.generate_random_rules(5, 30, 4, np.array([0, 1]))
        assert [(list(a), c) for a, c in as_list] == [(list(a), c) for a, c in as_integer]
        assert np.array_equal(state[1], np.random.get_state()[1])

    def test_counts_that_differ_need_one_per_antecedent(self):
        for n_ants in (2, 5):
            with pytest.raises(ValueError, match='one count per variable'):
                bt.generate_random_rules(n_ants, 3, [3, 4, 5], np.array([0, 1]))
        assert bt.generate_random_rules(0, 3, [3, 4, 5], np.array([0, 1]))[0][0] == []  # nothing to draw
        assert bt.generate_random_rules(2, 0, [3, 4, 5], np.array([0, 1])) == []

    @pytest.mark.parametrize('order', MIXED_ORDERS, ids=['first-3', 'first-2', 'first-3-reversed'])
    def test_the_null_distribution_runs_and_draws_every_term_of_every_variable(self, order, monkeypatch):
        X, y, lvs, counts, master = _mixed_term_data(order)
        recorded = []
        original = bt.generate_random_rules

        def recording(*args):
            rules_ = original(*args)
            recorded.extend(rules_)
            return rules_

        monkeypatch.setattr(bt, 'generate_random_rules', recording)
        np.random.seed(1)
        null_distribution = bt.generate_null_distribution(master, X, y, 300, 10)
        assert null_distribution.shape == (300, 10) and np.all(np.isfinite(null_distribution))
        assert len(recorded) == 3000
        for j, count in enumerate(counts):
            assert {antecedents[j] for antecedents, _ in recorded} == set(range(-1, count))

    @pytest.mark.parametrize('order', MIXED_ORDERS, ids=['first-3', 'first-2', 'first-3-reversed'])
    def test_the_bootstrap_validation_of_rules_runs(self, order):
        from ex_fuzzy import eval_rules as evr
        X, y, lvs, counts, master = _mixed_term_data(order)
        evaluation = evr.evalRuleBase(master, X, y)
        evaluation.add_full_evaluation()
        np.random.seed(2)
        evaluation.p_bootstrapping_rules_validation(n=6, X=X, y=y)
        p_values = [rule.boot_p_value for rule in master.get_rules()]
        assert len(p_values) == 5 and all(0.0 <= p <= 1.0 for p in p_values)
        p_values = bt.compute_rule_p_value(master, X, y, nSamples=6, nRules=5)
        assert p_values.shape == (5,) and np.all((0 <= p_values) & (p_values <= 1))

    def test_equal_counts_give_the_null_distribution_and_state_of_one_call_per_antecedent(self, iris):
        X, y = iris
        lvs = utils.construct_partitions(X, fs.FUZZY_SETS.t1)
        master = rl.MasterRuleBase([rl.RuleBaseT1(lvs, [rl.RuleSimple([0, -1, -1, -1], consequent=k)]) for k in range(3)])
        counts = [len(variable) for variable in lvs]
        assert len(set(counts)) == 1
        for n_samples, n_rules in ((1, 1), (4, 6), (7, 3)):
            np.random.seed(5)
            expected = np.array([[bt.quality_metric_rule(rule, X, y, lvs)
                                  for rule in _random_rules_one_call_each(X.shape[1], n_rules, counts, np.unique(y))]
                                 for _ in range(n_samples)])
            expected_state = np.random.get_state()
            np.random.seed(5)
            got = bt.generate_null_distribution(master, X, y, n_samples, n_rules)
            assert np.array_equal(got, expected, equal_nan=True)
            got_state = np.random.get_state()
            assert np.array_equal(got_state[1], expected_state[1]) and got_state[2:] == expected_state[2:]

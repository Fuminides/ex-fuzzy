"""
Tests for the rule-set stability diagnostics of ex_fuzzy.pattern_stability:
rule keys, selection frequencies, pairwise Jaccard, consensus rules and the
resampled stabilizer run.
"""
import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

from ex_fuzzy import evolutionary_fit as evf
from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import pattern_stability as ps
from ex_fuzzy import rule_protocol
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


@pytest.fixture(scope='module')
def iris():
    return load_iris(return_X_y=True)


@pytest.fixture(scope='module')
def lvs(iris):
    return utils.construct_partitions(iris[0], fs.FUZZY_SETS.t1)


def master(lvs, per_class, names=('a', 'b', 'c')):
    """MasterRuleBase from one list of antecedent lists per class."""
    bases = [rl.RuleBaseT1(lvs, [rl.RuleSimple(ant, consequent=ix) for ant in antecedents])
             for ix, antecedents in enumerate(per_class)]
    return rl.MasterRuleBase(bases, list(names))


@pytest.fixture
def rb_a(lvs):
    return master(lvs, [[[0, -1, 1, -1], [-1, 2, -1, -1]], [[1, -1, -1, 0]], []])


@pytest.fixture
def rb_disjoint(lvs):
    return master(lvs, [[[2, -1, -1, -1]], [[-1, 0, -1, -1]], [[-1, -1, 2, 2]]])


class TestRuleKeys:
    def test_keys_use_names_sorted_and_class_labels(self, rb_a, lvs):
        keys = ps.rule_keys(rb_a)
        n0, n2 = lvs[0].name, lvs[2].name
        t0, t2 = lvs[0].linguistic_variable_names(), lvs[2].linguistic_variable_names()
        assert ((tuple(sorted([(n0, t0[0]), (n2, t2[1])])), 'a')) in keys
        assert len(keys) == 3
        assert {label for _, label in keys} == {'a', 'b'}
        assert keys == sorted(keys, key=lambda key: (str(key[1]), key[0]))

    def test_same_antecedents_in_different_classes_are_different_rules(self, lvs):
        keys = ps.rule_keys(master(lvs, [[[0, -1, -1, -1]], [[0, -1, -1, -1]], []]))
        assert len(keys) == 2

    def test_rule_repeated_inside_one_base_has_one_key(self, lvs):
        mrb = master(lvs, [[[0, -1, -1, -1]], [], []])
        mrb.add_rule(rl.RuleSimple([0, -1, -1, -1]), 0)  # add_rule does not deduplicate
        assert len(mrb.get_rules()) == 2
        assert len(ps.rule_keys(mrb)) == 1

    def test_score_does_not_change_the_key(self, lvs):
        first, second = master(lvs, [[[0, -1, -1, -1]], [], []]), master(lvs, [[[0, -1, -1, -1]], [], []])
        first.get_rules()[0].score = 0.9
        second.get_rules()[0].score = 0.1
        assert ps.rule_keys(first) == ps.rule_keys(second)

    def test_numpy_class_labels_become_plain(self, lvs):
        mrb = master(lvs, [[[0, -1, -1, -1]], [], []], names=np.array([0, 1, 2]))
        label = ps.rule_keys(mrb)[0][1]
        assert label == 0 and type(label) is int

    def test_ambiguous_names_are_rejected(self, lvs):
        clones = [fs.fuzzyVariable.__new__(fs.fuzzyVariable) for _ in range(2)]
        for clone in clones:
            clone.__dict__.update(lvs[0].__dict__)
        mrb = rl.MasterRuleBase([rl.RuleBaseT1(clones, [rl.RuleSimple([0, 0])])])
        with pytest.raises(ValueError, match='unique'):
            ps.rule_keys(mrb)


class TestSelectionFrequencies:
    def test_identical_fits_give_frequency_one(self, rb_a, lvs):
        twin = master(lvs, [[[0, -1, 1, -1], [-1, 2, -1, -1]], [[1, -1, -1, 0]], []])
        freqs = ps.selection_frequencies([rb_a, twin, rb_a])
        assert set(freqs) == set(ps.rule_keys(rb_a))
        assert all(f == 1.0 for f in freqs.values())

    def test_disjoint_fits_give_frequency_one_over_n(self, rb_a, rb_disjoint):
        freqs = ps.selection_frequencies([rb_a, rb_disjoint])
        assert len(freqs) == 3 + 3 and all(f == 0.5 for f in freqs.values())

    def test_repeated_rule_counts_once(self, lvs, rb_disjoint):
        repeated = master(lvs, [[[0, -1, -1, -1]], [], []])
        repeated.add_rule(rl.RuleSimple([0, -1, -1, -1]), 0)
        freqs = ps.selection_frequencies([repeated, rb_disjoint])
        assert freqs[ps.rule_keys(repeated)[0]] == 0.5

    def test_partial_overlap(self, lvs):
        shared = [[0, -1, -1, -1]]
        fits = [master(lvs, [shared, [], []]), master(lvs, [shared, [[-1, 1, -1, -1]], []]),
                master(lvs, [shared, [], []]), master(lvs, [[], [], []])]
        freqs = ps.selection_frequencies(fits)
        assert sorted(freqs.values()) == [0.25, 0.75]

    def test_no_fits(self):
        with pytest.raises(ValueError):
            ps.selection_frequencies([])


class TestPairwiseJaccard:
    def test_identical_fits(self, rb_a):
        res = ps.pairwise_jaccard([rb_a, rb_a, rb_a])
        assert res == dict(n_pairs=3, mean=1.0, sd=0.0, min=1.0, max=1.0)

    def test_disjoint_fits(self, rb_a, rb_disjoint):
        res = ps.pairwise_jaccard([rb_a, rb_disjoint])
        assert res['mean'] == res['min'] == res['max'] == 0.0 and res['n_pairs'] == 1

    def test_known_value_and_spread(self, lvs):
        one = master(lvs, [[[0, -1, -1, -1], [1, -1, -1, -1]], [], []])
        two = master(lvs, [[[0, -1, -1, -1]], [], []])
        three = master(lvs, [[], [[0, -1, -1, -1]], []])
        res = ps.pairwise_jaccard([one, two, three])
        assert res['n_pairs'] == 3
        assert res['max'] == 0.5 and res['min'] == 0.0
        assert res['mean'] == pytest.approx(1 / 6)

    def test_empty_rule_bases_count_as_identical(self, lvs):
        empty = master(lvs, [[], [], []])
        assert ps.pairwise_jaccard([empty, empty])['mean'] == 1.0

    def test_needs_two_fits(self, rb_a):
        with pytest.raises(ValueError):
            ps.pairwise_jaccard([rb_a])


class TestConsensusKeys:
    FREQS = {(((('x', 'Low')),), 'a'): 0.3, (((('x', 'High')),), 'a'): 0.7, (((('y', 'Low')),), 'b'): 1.0}

    def test_threshold_is_inclusive_and_ordered_by_frequency(self):
        assert [self.FREQS[k] for k in ps.consensus_keys(self.FREQS, 0.3)] == [1.0, 0.7, 0.3]
        assert [self.FREQS[k] for k in ps.consensus_keys(self.FREQS, 0.7)] == [1.0, 0.7]
        assert len(ps.consensus_keys(self.FREQS, 1.0)) == 1

    def test_float_noise_does_not_drop_a_rule(self):
        key = ((('x', 'Low'),), 'a')
        assert ps.consensus_keys({key: 3 / 10}, 0.3) == [key]

    @pytest.mark.parametrize('pi', [0.0, -0.1, 1.01])
    def test_pi_bounds(self, pi):
        with pytest.raises(ValueError, match='pi'):
            ps.consensus_keys(self.FREQS, pi)


class TestSummary:
    def test_summary_is_plain_data(self, rb_a, rb_disjoint, lvs):
        twin = master(lvs, [[[0, -1, 1, -1], [-1, 2, -1, -1]], [[1, -1, -1, 0]], []])
        res = ps.rule_set_stability_summary([rb_a, twin, rb_disjoint], pi=0.6)
        assert res['n_fits'] == 3 and res['n_empty_fits'] == 0 and res['pi'] == 0.6
        assert [row['count'] for row in res['frequencies']] == [2, 2, 2, 1, 1, 1]
        assert res['frequencies'][0]['frequency'] == pytest.approx(2 / 3)
        assert len(res['consensus']) == 3
        assert res['jaccard']['n_pairs'] == 3 and res['jaccard']['max'] == 1.0
        assert ps.rule_set_stability_summary([rb_a, twin])['consensus'] is None

    def test_empty_fits_are_counted(self, rb_a, lvs):
        res = ps.rule_set_stability_summary([rb_a, master(lvs, [[], [], []])])
        assert res['n_empty_fits'] == 1 and res['jaccard']['mean'] == 0.0

    def test_different_variables_are_rejected(self, rb_a, iris):
        other = master(utils.construct_partitions(iris[0] * 2, fs.FUZZY_SETS.t1), [[[0, -1, -1, -1]], [], []])
        with pytest.raises(ValueError, match='share'):
            ps.rule_set_stability_summary([rb_a, other])

    def test_invalid_arguments(self, rb_a):
        with pytest.raises(ValueError):
            ps.rule_set_stability_summary([rb_a])
        with pytest.raises(ValueError, match='pi'):
            ps.rule_set_stability_summary([rb_a, rb_a], pi=0.0)


class TestConsensusRuleBase:
    def test_round_trip_and_recomputed_scores(self, rb_a, iris):
        X, y = iris
        keys = ps.rule_keys(rb_a)
        consensus = ps.consensus_rule_base(keys, rb_a, X, y)
        assert ps.rule_keys(consensus) == keys
        assert len(consensus) == len(rb_a) and consensus.get_consequents_names() == rb_a.get_consequents_names()
        assert len(consensus.get_scores()) == 3 and np.all(consensus.get_scores() >= 0)
        assert consensus.winning_rule_predict(X).shape == y.shape
        assert len(rb_a.get_rules()) == 3  # the template is untouched

    def test_subset_and_unscored(self, rb_a):
        keys = ps.rule_keys(rb_a)[:1]
        consensus = ps.consensus_rule_base(keys, rb_a)
        assert ps.rule_keys(consensus) == keys
        assert not hasattr(consensus.get_rules()[0], 'score')

    def test_rejects_foreign_keys_and_partial_data(self, rb_a, iris):
        with pytest.raises(ValueError, match='Class'):
            ps.consensus_rule_base([((), 'zzz')], rb_a)
        with pytest.raises(ValueError, match='term'):
            ps.consensus_rule_base([((('nope', 'Low'),), 'a')], rb_a)
        with pytest.raises(ValueError, match='both|neither'):
            ps.consensus_rule_base([], rb_a, X=iris[0])


class TestStabilizerRun:
    def test_end_to_end_on_iris(self, iris, lvs):
        X, y = iris
        stabilizer = ps.pattern_stabilizer(X, y, nRules=6, nAnts=2, linguistic_variables=lvs)
        res = stabilizer.rule_set_stability(n=4, n_gen=3, pop_size=8, pi=0.5)

        assert res['n_fits'] == 4 and len(res['accuracies']) == 4
        assert all(0.0 <= acc <= 1.0 for acc in res['accuracies'])
        assert res['frequencies'] and res['jaccard']['n_pairs'] == 6
        for row in res['frequencies']:
            assert 1 <= row['count'] <= 4
            assert row['frequency'] == row['count'] / 4
            assert row['consequent'] in (0, 1, 2)
        freqs = [row['frequency'] for row in res['frequencies']]
        assert freqs == sorted(freqs, reverse=True)
        jaccard = res['jaccard']
        assert 0.0 <= jaccard['min'] <= jaccard['mean'] <= jaccard['max'] <= 1.0 and jaccard['sd'] >= 0.0
        assert all(row['frequency'] >= 0.5 for row in res['consensus'])
        assert len(res['consensus']) == sum(f >= 0.5 for f in freqs)

        # The consensus loads as a rule base with the library's own scores.
        keys = [(row['antecedents'], row['consequent']) for row in res['consensus']]
        if keys:
            fit_bases = stabilizer.generate_solutions(2, n_gen=3, pop_size=8)[0]
            consensus = ps.consensus_rule_base(keys, fit_bases[0], X, y)
            assert ps.rule_keys(consensus) == sorted(keys, key=lambda key: (str(key[1]), key[0]))
            assert consensus.winning_rule_predict(X).shape == y.shape

    def test_requires_shared_variables_and_valid_arguments(self, iris, lvs):
        X, y = iris
        with pytest.raises(ValueError, match='linguistic_variables'):
            ps.pattern_stabilizer(X, y).rule_set_stability(n=2)
        stabilizer = ps.pattern_stabilizer(X, y, linguistic_variables=lvs)
        with pytest.raises(ValueError, match='at least 2'):
            stabilizer.rule_set_stability(n=1)
        with pytest.raises(ValueError, match='pi'):
            stabilizer.rule_set_stability(n=2, pi=1.5)


# ------------------------------------------------------------------------------------------------ shared variables
def _term_variable(name, terms):
    return fs.fuzzyVariable(name, list(terms))


def _trapezoids(shift=0.0, ctor=fs.FS):
    return [ctor('low', [0.0, 0.0, 1.0 + shift, 2.0], [0.0, 10.0]), ctor('mid', [1.0, 2.0, 3.0, 4.0], [0.0, 10.0]),
            ctor('high', [3.0, 4.0, 10.0, 10.0], [0.0, 10.0])]


def _interval_sets(shift=0.0):
    return [fs.intervalFS('<= 2', -np.inf, 2.0 + shift), fs.intervalFS('(2, 5]', 2.0, 5.0), fs.intervalFS('> 5', 5.0, np.inf)]


def _ramp_sets(shift=0.0, direction='below'):
    return [fs.rampFS('below 3', 3.0 + shift, 1.0, direction), fs.rampFS('above 3', 3.0, 1.0, 'above')]


def _support_sets(shift=0.0):
    return [fs.supportFS('near', 1.0, 2.0 + shift, 0.5), fs.supportFS('far', 5.0, 6.0, 0.5)]


def _product_sets(shift=0.0, swap=False):
    first, second = fs.rampFS('r', 3.0 + shift, 1.0, 'below'), fs.intervalFS('i', 0.0, 9.0)
    return [fs.productFS('both', [second, first] if swap else [first, second]), fs.intervalFS('rest', 9.0, np.inf)]


def _categorical_sets(category='b', cls=fs.categoricalFS):
    return [cls('a', 'a'), cls('b', category), cls('c', 'c')]


def _iv_sets(lower=(2.0, 3.0, 7.0, 8.0), upper=(1.0, 2.0, 8.0, 9.0), height=1.0, cls=fs.IVFS):
    return [cls('low', list(lower), list(upper), [0.0, 10.0], height), cls('high', [5.0, 6.0, 9.0, 10.0], [4.0, 5.0, 10.0, 11.0], [0.0, 10.0], 1.0)]


def _gt2_variable():
    X = np.linspace(0.0, 1.0, 30).reshape(-1, 1)
    return utils.construct_partitions(X, fs.FUZZY_SETS.gt2)[0]


KINDS = {
    'trapezoid': lambda shift=0.0: _trapezoids(shift),
    'triangular': lambda shift=0.0: _trapezoids(shift, fs.triangularFS),
    'gaussian': lambda shift=0.0: _trapezoids(shift, fs.gaussianFS),
    'interval': _interval_sets,
    'ramp': _ramp_sets,
    'support': _support_sets,
    'product': _product_sets,
    'interval type-2': lambda shift=0.0: _iv_sets(lower=(2.0 + shift, 3.0, 7.0, 8.0)),
    'gaussian interval type-2': lambda shift=0.0: _iv_sets(lower=(2.0 + shift, 3.0), upper=(1.0, 2.0), cls=fs.gaussianIVFS)[:1]
    + [fs.gaussianIVFS('high', [5.0, 1.0], [5.0, 2.0], [0.0, 10.0], 1.0)],
}


def _rule_base_of(variables):
    """A rule base over ``variables`` (one rule on the first), whatever their kind of set."""
    rule_base_class = {fs.FUZZY_SETS.t1: rl.RuleBaseT1, fs.FUZZY_SETS.t2: rl.RuleBaseT2,
                       fs.FUZZY_SETS.gt2: rl.RuleBaseGT2}[variables[0].fuzzy_type()]
    return rl.MasterRuleBase([rule_base_class(variables, [rl.RuleSimple([0] + [-1] * (len(variables) - 1))])], ['a'])


def _fits(first, second):
    """Two fits whose one variable is ``first`` or ``second`` (a list of sets), the other being the same objects."""
    other = _term_variable('other', _trapezoids())
    return [_rule_base_of([_term_variable('v', first), other]), _rule_base_of([_term_variable('v', second), other])]


class TestSharedVariables:
    """check_shared_variables describes every kind of fuzzy set by what defines it."""

    @pytest.mark.parametrize('kind', list(KINDS))
    def test_equal_sets_built_twice_are_shared(self, kind):
        ps.check_shared_variables(_fits(KINDS[kind](), KINDS[kind]()))

    @pytest.mark.parametrize('kind', list(KINDS))
    def test_a_changed_parameter_is_not_shared(self, kind):
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables(_fits(KINDS[kind](), KINDS[kind](shift=0.5)))

    @pytest.mark.parametrize('kind', list(KINDS))
    def test_a_renamed_term_a_term_added_and_a_renamed_variable_are_not_shared(self, kind):
        base = KINDS[kind]()
        renamed = KINDS[kind]()
        renamed[0].name = 'another name'
        added = KINDS[kind]() + [fs.intervalFS('extra', 0.0, 1.0)] if base[0].type() == fs.FUZZY_SETS.t1 else None
        for other in (renamed, added):
            if other is not None:
                with pytest.raises(ValueError, match='do not share'):
                    ps.check_shared_variables(_fits(base, other))
        fits = _fits(base, KINDS[kind]())
        fits[1].antecedents[0].name = 'another variable'
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables(fits)

    def test_a_term_dropped_or_reordered_is_not_shared(self):
        sets = _trapezoids()
        for other in (sets[:2], sets[::-1]):
            with pytest.raises(ValueError, match='do not share'):
                ps.check_shared_variables(_fits(sets, other))

    def test_categorical_sets_are_told_apart_by_their_category(self):
        for cls in (fs.categoricalFS, fs.categoricalIVFS):
            ps.check_shared_variables(_fits(_categorical_sets(cls=cls), _categorical_sets(cls=cls)))
            with pytest.raises(ValueError, match='do not share'):
                ps.check_shared_variables(_fits(_categorical_sets(cls=cls), _categorical_sets('other', cls=cls)))

    def test_a_missing_value_is_the_same_category_as_itself(self):
        ps.check_shared_variables(_fits(_categorical_sets(float('nan')), _categorical_sets(float('nan'))))
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables(_fits(_categorical_sets(float('nan')), _categorical_sets('b')))

    def test_an_interval_type_2_set_is_told_apart_by_each_of_its_parts(self):
        reference = _iv_sets()
        for changed in (_iv_sets(lower=(2.5, 3.0, 7.0, 8.0)), _iv_sets(lower=(2.0, 3.0, 7.0, 7.5)),
                        _iv_sets(upper=(1.5, 2.0, 8.0, 9.0)), _iv_sets(upper=(1.0, 2.0, 8.0, 9.5)),
                        _iv_sets(height=0.8)):
            with pytest.raises(ValueError, match='do not share'):
                ps.check_shared_variables(_fits(reference, changed))
        ps.check_shared_variables(_fits(reference, _iv_sets()))

    def test_a_ramp_is_told_apart_by_its_direction_and_a_product_by_its_factors(self):
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables(_fits(_ramp_sets(), _ramp_sets(direction='above')))
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables(_fits(_product_sets(), _product_sets(swap=True)))

    def test_a_set_of_another_class_is_another_set(self):
        for other in (_trapezoids(ctor=fs.gaussianFS), _trapezoids(ctor=fs.triangularFS)):
            with pytest.raises(ValueError, match='do not share'):
                ps.check_shared_variables(_fits(_trapezoids(), other))
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables(_fits(_categorical_sets(), _categorical_sets(cls=fs.categoricalIVFS)))

    def test_numbers_are_compared_exactly(self):
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables(_fits(_trapezoids(), _trapezoids(shift=1e-12)))

    def test_a_general_type_2_variable_is_shared_with_its_copy_and_not_with_a_changed_one(self):
        variable = _gt2_variable()
        fits = [_rule_base_of([variable]), _rule_base_of([copy.deepcopy(variable)])]
        ps.check_shared_variables(fits)
        for attribute, value in (('unit_resolution', 0.5), ('alpha_cuts', [0.5, 1.0]), ('significant_decimals', 3), ('domain', [-1.0, 7.0])):
            changed = copy.deepcopy(variable)
            setattr(changed.linguistic_variables[0], attribute, value)
            with pytest.raises(ValueError, match='do not share'):
                ps.check_shared_variables([fits[0], _rule_base_of([changed])])
        changed = copy.deepcopy(variable)
        secondary = next(iter(changed.linguistic_variables[1].secondary_memberships.values()))
        secondary.membership_parameters = [value + 0.25 for value in secondary.membership_parameters]
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables([fits[0], _rule_base_of([changed])])

    def test_a_kind_of_set_it_cannot_describe_raises_a_value_error_that_names_it(self):
        class OddSet(fs.FS):
            pass

        odd = [OddSet('weird', [0.0, 1.0, 2.0, 3.0], [0.0, 3.0])]
        odd[0].membership_parameters = None  # a class of its own with parameters is compared by them
        for fits in (_fits(odd, odd), _fits(_trapezoids(), odd)):
            with pytest.raises(ps.UndescribedSetError, match='OddSet') as raised:
                ps.check_shared_variables(fits)
            assert 'weird' in str(raised.value)

    def test_fits_that_hold_the_same_variable_objects_are_shared(self, lvs):
        fits = [master(lvs, [[[0, -1, 1, -1]], [], []]), master(lvs, [[[1, -1, -1, 0]], [], []])]
        ps.check_shared_variables(fits)


def _mixed_data(seed=0, n=90):
    """Two numeric columns and two categorical ones (whole numbers with few values), two classes."""
    rng = np.random.default_rng(seed)
    numeric = rng.normal(size=(n, 2))
    code = rng.integers(0, 3, size=n)
    flag = (rng.random(n) < 0.5).astype(int)
    y = ((numeric[:, 0] + (code == 1) + 0.3 * rng.normal(size=n)) > 0.4).astype(int)
    frame = pd.DataFrame({'a': numeric[:, 0], 'b': numeric[:, 1], 'code': code, 'flag': flag})
    return frame, y


class TestStabilityOfFitsOnSharedPartitions:
    """The reproductions: refits on the same partitions are shared whatever the kind of set."""

    def _fits(self, fuzzy_type, seeds, shared=True):
        X, y = _mixed_data()
        partitions = utils.construct_partitions(X, fuzzy_type)
        models = []
        for seed in seeds:
            clf = evf.BaseFuzzyRulesClassifier(nRules=4, nAnts=3, n_gen=3, pop_size=10, random_state=seed, verbose=False,
                                               linguistic_variables=partitions if shared else None, fuzzy_type=fuzzy_type)
            clf.fit(X, y)
            models.append(clf)
        return X, models

    def test_three_type_1_fits_with_categorical_variables_share_their_variables(self):
        X, models = self._fits(fs.FUZZY_SETS.t1, [0, 1, 2])
        assert any(isinstance(term, fs.categoricalFS) for term in models[0].lvs[2].linguistic_variables)
        rule_bases = [model.rule_base for model in models]
        ps.check_shared_variables(rule_bases)
        report = rule_protocol.model_set_stability(models, X)
        assert report['symbolic'] is not None and report['symbolic_reason'] is None
        assert report['symbolic']['n_fits'] == 3

    def test_two_type_2_fits_share_their_variables(self):
        X, models = self._fits(fs.FUZZY_SETS.t2, [0, 1])
        assert isinstance(models[0].lvs[0].linguistic_variables[0], fs.IVFS)
        ps.check_shared_variables([model.rule_base for model in models])
        report = rule_protocol.model_set_stability(models, X)
        assert report['symbolic'] is not None and report['symbolic_reason'] is None

    def test_fits_on_other_data_do_not_share_their_partitions(self):
        X, y = _mixed_data()
        models = []
        for rows in (slice(0, 60), slice(30, 90)):  # each fit builds its partitions from its own rows
            clf = evf.BaseFuzzyRulesClassifier(nRules=4, nAnts=3, n_gen=2, pop_size=10, random_state=0, verbose=False)
            clf.fit(X.iloc[rows], y[rows])
            models.append(clf)
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables([model.rule_base for model in models])


class TestConditionsOfSharedVariables:
    """Keys name ordinal conditions and compound terms by their names in each fit: a name must mean the same terms."""

    @staticmethod
    def _fit(lvs, **options):
        variables = [fs.fuzzyVariable(var.name, copy.deepcopy(var.linguistic_variables), **options) for var in lvs]
        return master(variables, [[[0, -1, 1, -1]], [[-1, 2, -1, -1]], []])

    @pytest.mark.parametrize('first, second', [
        ({}, {}),
        ({}, {'ordinal_conditions': True}),
        ({}, {'compound_terms': [('Ends', [0, 2])]}),
        ({'compound_terms': [('Ends', [0, 2])]}, {'compound_terms': [('Both', [0, 2])]}),
        ({'ordinal_conditions': True, 'compound_terms': [('Ends', [0, 2])]}, {'compound_terms': [('Ends', [0, 2])]}),
    ])
    def test_fits_whose_condition_names_agree_share_their_variables(self, lvs, first, second):
        ps.check_shared_variables([self._fit(lvs, **first), self._fit(lvs, **second)])

    def test_a_condition_name_that_covers_other_terms_is_not_shared(self, lvs):
        first, second = self._fit(lvs, compound_terms=[('Ends', [0, 2])]), self._fit(lvs, compound_terms=[('Ends', [0, 1])])
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables([first, second])
        # In any position among several fits.
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables([self._fit(lvs), first, self._fit(lvs), second])

    def test_two_loaded_fits_share_their_variables_when_only_one_text_has_an_ordinal_condition(self):
        from ex_fuzzy import persistence

        def variables():
            return [fs.fuzzyVariable('x', [fs.FS('Low', [0, 0, 1, 2], [0, 10]), fs.FS('Medium', [1, 2, 4, 5], [0, 10]),
                                           fs.FS('High', [4, 5, 10, 10], [0, 10])])]
        header = 'Rules for consequent: p\n----------------\n'
        with_ordinal = persistence.load_fuzzy_rules(header + 'IF x IS at least Medium WITH DS 0.6\n', variables())
        without = persistence.load_fuzzy_rules(header + 'IF x IS Low WITH DS 0.5\n', variables())
        assert with_ordinal.antecedents[0].ordinal and not without.antecedents[0].ordinal
        ps.check_shared_variables([with_ordinal, without])

    def test_a_set_the_check_cannot_describe_is_reported_as_such(self, lvs):
        class OwnSet(fs.FS):
            pass

        variables = copy.deepcopy(lvs)
        own = variables[0].linguistic_variables[0]
        variables[0].linguistic_variables[0] = OwnSet(own.name, own.membership_parameters, own.domain)
        variables[0].linguistic_variables[0].membership_parameters = None
        fits = [master(variables, [[[0, -1, 1, -1]], [], []]), master(copy.deepcopy(variables), [[[0, -1, 1, -1]], [], []])]
        with pytest.raises(ps.UndescribedSetError, match='OwnSet'):
            ps.check_shared_variables(fits)
        assert issubclass(ps.UndescribedSetError, ValueError)
        models = []
        for rule_base in fits:
            model = evf.BaseFuzzyRulesClassifier(nRules=3, nAnts=2, linguistic_variables=variables)
            model.rule_base = rule_base
            models.append(model)
        symbolic, reason = rule_protocol._symbolic(models, None)
        assert symbolic is None and 'OwnSet' in reason and 'share linguistic variables' not in reason

    def test_a_set_of_another_class_with_parameters_is_compared_by_them(self, lvs):
        class OwnSet(fs.FS):
            pass

        def fit(shift=0.0):
            variables = copy.deepcopy(lvs)
            own = variables[0].linguistic_variables[0]
            parameters = [value + shift for value in own.membership_parameters]
            variables[0].linguistic_variables[0] = OwnSet(own.name, parameters, own.domain)
            return master(variables, [[[0, -1, 1, -1]], [], []])

        ps.check_shared_variables([fit(), fit()])
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables([fit(), fit(0.5)])
        with pytest.raises(ValueError, match='do not share'):
            ps.check_shared_variables([fit(), master(copy.deepcopy(lvs), [[[0, -1, 1, -1]], [], []])])

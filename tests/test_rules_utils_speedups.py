"""Exactness of the speed-ups of ``rules.py``, ``utils.py`` and the imports of ``fuzzy_sets.py``, ``vis_rules.py``
and ``persistence.py``.

Each test pins a fast route against a computation written here the slow way, so that it keeps its meaning once the
code it replaced is gone. Everything is compared bit for bit, never with a tolerance."""
import copy

import numpy as np
import pytest

from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import rules as rl
from ex_fuzzy import utils


def same_bits(a, b):
    """Same dtype, shape and bytes (so also the sign of zeros and the payload of NaNs)."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def make_master(seed, kind='t1', fmt='dense', features=7, terms=3, per_class=(4, 3, 5), max_conditions=4, tnorm=np.prod):
    """A rule base built by hand through the public constructors (one antecedents list for every class)."""
    rng = np.random.default_rng(seed)
    train = rng.normal(size=(150, features)) * 2
    fuzzy_type = fs.FUZZY_SETS.t1 if kind == 't1' else fs.FUZZY_SETS.t2
    variables = utils.construct_partitions(train, fuzzy_type, n_partitions=terms, detect_categorical=False)
    base_class = rl.RuleBaseT1 if kind == 't1' else rl.RuleBaseT2
    bases = []
    for klass, count in enumerate(per_class):
        made = []
        for _ in range(count):
            codes = [-1] * features
            for feature in rng.choice(features, size=int(rng.integers(1, max_conditions + 1)), replace=False):
                codes[int(feature)] = int(rng.integers(0, terms))
            rule = (rl.SparseRule({f: c for f, c in enumerate(codes) if c != -1}, klass, n_features=features) if fmt == 'sparse'
                    else rl.RuleSimple(codes, klass))
            rule.score, rule.weight = float(rng.uniform(0.1, 1.0)), float(rng.uniform(0.1, 1.0))
            made.append(rule)
        bases.append(base_class(variables, made, tnorm=tnorm))
    master = rl.MasterRuleBase(bases)
    master.class_priors = np.array([0.4, 0.4, 0.2][:len(per_class)])
    return master


# --------------------------------------------------------------------------------------------------- RULES-08
@pytest.mark.parametrize('kind', ['t1', 't2'])
@pytest.mark.parametrize('fmt', ['dense', 'sparse'])
def test_a_copy_shares_its_antecedents_between_its_rule_bases_as_the_original_does(kind, fmt):
    master = make_master(3, kind=kind, fmt=fmt)
    assert master._shared_used_features() is not None
    copied = master.copy()
    assert copied._shared_used_features() is not None
    lists = {id(base.antecedents) for base in copied.rule_bases}
    assert len(lists) == 1 and copied.antecedents is copied.rule_bases[0].antecedents
    # a copy of a copy, and a shallow copy, keep the sharing too
    assert copied.copy()._shared_used_features() is not None
    assert master.copy(deep=False)._shared_used_features() is not None


@pytest.mark.parametrize('kind', ['t1', 't2'])
def test_a_copy_shares_nothing_with_the_original(kind):
    master = make_master(5, kind=kind)
    copied = master.copy()
    assert copied.antecedents is not master.antecedents
    for variable, original in zip(copied.antecedents, master.antecedents):
        assert variable is not original
        assert variable.linguistic_variables is not original.linguistic_variables
    for base, original in zip(copied.rule_bases, master.rule_bases):
        assert base is not original and base.rules is not original.rules
        assert all(rule is not other for rule, other in zip(base.rules, original.rules))
    # editing the copy leaves the original alone
    before = list(master.rule_bases[0].rules[0].antecedents)
    copied.rule_bases[0].rules[0][0] = 2 if before[0] != 2 else 1
    assert master.rule_bases[0].rules[0].antecedents == before
    copied.antecedents[0].linguistic_variables[0].name = 'edited'
    assert master.antecedents[0].linguistic_variables[0].name != 'edited'
    assert all(base.antecedents[0].linguistic_variables[0].name == 'edited' for base in copied.rule_bases)


@pytest.mark.parametrize('kind', ['t1', 't2'])
@pytest.mark.parametrize('fmt', ['dense', 'sparse'])
def test_a_copy_answers_as_the_original_does(kind, fmt):
    master = make_master(7, kind=kind, fmt=fmt)
    copied = master.copy()
    X = np.random.default_rng(1).normal(size=(40, 7)) * 3
    assert same_bits(master.compute_firing_strengths(X), copied.compute_firing_strengths(X))
    assert same_bits(master.compute_association_degrees(X), copied.compute_association_degrees(X))
    for original, other in zip(master.winning_rule_predict(X), copied.winning_rule_predict(X)):
        assert same_bits(original, other)
    assert same_bits(master.predict(X), copied.predict(X))


def test_rule_bases_that_did_not_share_their_antecedents_do_not_share_the_copies():
    master = make_master(9)
    other = make_master(9)
    master.rule_bases[1].antecedents = other.rule_bases[1].antecedents      # an equal list that is another object
    assert master._shared_used_features() is None
    copied = master.copy()
    assert copied._shared_used_features() is None
    assert copied.rule_bases[0].antecedents is copied.rule_bases[2].antecedents
    assert copied.rule_bases[1].antecedents is not copied.rule_bases[0].antecedents
    X = np.random.default_rng(2).normal(size=(30, 7)) * 3
    assert same_bits(master.compute_firing_strengths(X), copied.compute_firing_strengths(X))


def test_a_rule_base_class_that_defines_its_own_copy_is_still_copied_by_it():
    calls = []

    class Mine(rl.RuleBaseT1):
        def copy(self):
            calls.append(self)
            return super().copy()

    master = make_master(11)
    bases = [Mine(base.antecedents, base.rules, tnorm=base.tnorm) for base in master.rule_bases]
    copied = rl.MasterRuleBase(bases).copy()
    assert len(calls) == 3 and len(copied.rule_bases) == 3
    assert all(type(base) is rl.RuleBaseT1 for base in copied.rule_bases)


def test_a_copy_keeps_the_other_attributes_of_the_master():
    master = make_master(13)
    master.pruning_tolerance, master.proba_weights = 0.25, (1.0, 2.0)
    master.consequent_names = ['a', 'b', 'c']
    copied = master.copy()
    assert copied.pruning_tolerance == 0.25 and copied.proba_weights == (1.0, 2.0)
    assert copied.consequent_names == ['a', 'b', 'c'] and copied.consequent_names is not master.consequent_names
    assert same_bits(copied.class_priors, master.class_priors) and copied.class_priors is not master.class_priors
    assert copied.ds_mode == master.ds_mode and copied.allow_unknown == master.allow_unknown

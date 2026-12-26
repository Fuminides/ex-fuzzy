"""
Tests for ex_fuzzy.rule_card: the auditable record of a fitted rule model and its evidence.
"""
import hashlib
import json

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import ex_fuzzy
from ex_fuzzy import rule_card
from ex_fuzzy import rule_import as ri
from ex_fuzzy import rule_protocol as rp
from ex_fuzzy.rule_card import RuleCard


@pytest.fixture(scope='module')
def wine():
    X, y = load_wine(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(X))
    train, test = order[:120], order[120:]
    return X[train], y[train], X[test], y[test]


@pytest.fixture(scope='module')
def tree(wine):
    X_train, y_train, _, _ = wine
    return DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)


@pytest.fixture(scope='module')
def card(tree, wine):
    X_train, y_train, X_test, y_test = wine
    return RuleCard.from_model(tree, X_train, y_train, X_test, y_test, controls=5, random_state=0,
                               notes='Wine, a first look.')


def _without_clock(data: dict) -> dict:
    data = dict(data, created_utc=None)
    data['settings'] = dict(data['settings'], seconds=None)
    return data


def test_card_records_model_data_and_build(card, tree, wine):
    X_train, y_train, X_test, _ = wine
    d = card.to_dict()
    assert d['format'] == 'ex_fuzzy.rule_card' and d['version'] == 1
    model = ri.as_rule_classifier(tree)
    assert d['model']['size'] == model.complexity()
    assert d['model']['rules_text'] == model.print_rules(return_rules=True)
    assert d['model']['classes'] == [0, 1, 2]
    assert d['model']['inference'] == 'winning_rule' and d['model']['terms'] == 'crisp'
    assert d['data']['train']['n_samples'] == 120 and d['data']['test']['n_samples'] == len(X_test)
    assert d['data']['train']['sha256'] == hashlib.sha256(np.ascontiguousarray(X_train, dtype=float).tobytes()).hexdigest()
    assert sum(count for _, count in d['data']['train']['class_counts']) == len(y_train)
    assert d['build']['learner'] == 'sklearn.tree._classes.DecisionTreeClassifier'
    assert d['build']['params']['max_depth'] == 3 and d['build']['random_state'] == 0
    assert d['build']['ex_fuzzy_version'] == ex_fuzzy.__version__ and d['build']['surrogate'] is None
    np.testing.assert_array_equal(card.load_model().predict(X_test), tree.predict(X_test))


def test_adequacy_is_on_held_out_data_and_labels_its_validity(card, tree, wine):
    X_train, y_train, X_test, y_test = wine
    a = card['adequacy']
    assert a['data'] == 'test'
    assert a['predictive']['test']['accuracy'] == pytest.approx(np.mean(tree.predict(X_test) == y_test))
    assert a['predictive']['train']['accuracy'] == pytest.approx(np.mean(tree.predict(X_train) == y_train))
    assert a['evidence']['test']['validity'] == 'valid' and a['evidence']['train']['validity'] == 'naive'
    evidence = rp.rule_evidence(tree, X_test, y_test)
    assert a['share_significant'] == evidence['share_significant']
    assert len(a['rules']) == evidence['n_rules']
    for row, expected in zip(a['rules'], evidence['rules']):
        assert row['q_value'] == expected['q_value']
        assert row['significant'] == (expected['q_value'] is not None and expected['q_value'] <= 0.05)
        assert 'train_q_value' in row and isinstance(row['rule'], str)


def test_controls_compare_observed_with_nulls(card):
    c = card['controls']
    # Every interval of an exact tree is used by its rules: the random bases draw from tertiles of X_train.
    assert c['random_rule_base']['terms'].startswith('crisp tertile intervals')
    assert c['random_rule_base']['vocabulary']['n_conditions_available'] == 3 * 13
    assert c['data'] == 'test' and c['draws'] == 5
    assert c['permuted_labels']['n'] == 5 and c['random_rule_base']['n'] == 5
    assert c['permuted_labels']['share_significant'] <= 0.5
    assert c['observed']['share_significant'] >= c['random_rule_base']['share_significant']
    assert 1 / 6 <= c['random_rule_base']['p_value']['share_significant'] <= 1.0


def test_claim_scope_and_notes(card):
    scope = card['claim_scope']
    assert scope['statement'].startswith(rule_card.CLAIM_SCOPE[:40]) and 'causal' in scope['statement']
    assert scope['notes'] == ['Wine, a first look.']


def test_json_round_trip_and_safety(card):
    text = card.to_json()
    json.loads(text, parse_constant=lambda name: pytest.fail(f'{name} in the JSON'))
    again = RuleCard.from_json(text)
    assert again == card and again.to_dict() == card.to_dict()
    json.dumps(card.to_dict(), allow_nan=False)
    with pytest.raises(ValueError, match='Not a rule card'):
        RuleCard.from_json('{"format": "other"}')
    with pytest.raises(ValueError, match='version'):
        RuleCard.from_json(json.dumps(dict(card.to_dict(), version=99)))


def test_same_seed_same_card(tree, wine):
    X_train, y_train, X_test, y_test = wine
    first = RuleCard.from_model(tree, X_train, y_train, X_test, y_test, controls=3, random_state=1).to_dict()
    second = RuleCard.from_model(tree, X_train, y_train, X_test, y_test, controls=3, random_state=1).to_dict()
    assert _without_clock(first) == _without_clock(second)


def test_renderings(card):
    markdown = card.to_markdown()
    for heading in ('# Rule card: DecisionTreeClassifier', '## Claim scope', '## Model', '## Data (observation base)',
                    '## Build', '## Adequacy (on test)', '## Evidence per rule', '## Controls', '## Record'):
        assert heading in markdown
    assert '| # | rule | class |' in markdown and 'q (train, naive)' in markdown
    page = card.to_html()
    assert page.startswith('<!DOCTYPE html>') and '<table>' in page and '</html>' in page
    assert 'http' not in page.split('<body>')[1]  # self-contained: no external resources
    fragment = card._repr_html_()
    assert not fragment.startswith('<!DOCTYPE') and '<style>' in fragment
    short = card.to_markdown(max_rules=2, max_text_lines=1)
    assert 'more rules in' in short and 'more lines in' in short


def test_train_only_card_is_naive(tree, wine):
    X_train, y_train, _, _ = wine
    card = RuleCard.from_model(tree, X_train, y_train, controls=2, random_state=0)
    assert card['adequacy']['data'] == 'train'
    assert list(card['adequacy']['evidence']) == ['train']
    assert card['adequacy']['evidence']['train']['validity'] == 'naive'
    assert card['controls']['data'] == 'train'
    assert card['data']['test'] is None
    assert 'naive' in card.to_markdown()


def test_model_only_card_and_no_controls(tree, wine):
    card = RuleCard.from_model(tree)
    assert card['adequacy'] is None and card['controls'] is None and card['stability'] is None
    assert card['data'] == {'train': None, 'test': None}
    assert '## Model' in card.to_markdown() and '## Adequacy' not in card.to_markdown()
    X_train, y_train, X_test, y_test = wine
    assert RuleCard.from_model(tree, X_test=X_test, y_test=y_test, controls=0)['controls'] is None
    given_form = RuleCard.from_model(ri.as_rule_classifier(tree))
    assert given_form['build']['learner'] is None and 'not recorded' in given_form['build']['note']
    without_form = RuleCard.from_model(tree, include_rule_form=False)
    assert without_form['model']['rule_form'] is None
    with pytest.raises(ValueError, match='no rule form'):
        without_form.load_model()


def test_stability_from_models_or_a_result(wine):
    X_train, y_train, X_test, y_test = wine
    fits = [DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X_train[rows], y_train[rows])
            for seed, rows in enumerate(np.random.default_rng(0).integers(0, len(X_train), size=(3, len(X_train))))]
    card = RuleCard.from_model(fits[0], X_train, y_train, X_test, y_test, controls=0, other_models=fits[1:])
    assert card['stability']['n_fits'] == 3 and card['stability']['n_reference'] == len(X_test)
    assert '## Stability' in card.to_markdown()
    given = rp.model_set_stability(fits, X_test)
    card = RuleCard.from_model(fits[0], X_test=X_test, y_test=y_test, controls=0, other_models=given)
    assert card['stability']['source'] == 'given'
    assert card['stability']['prediction'] == json.loads(json.dumps(given['prediction']))
    with pytest.raises(ValueError, match='model_set_stability'):
        RuleCard.from_model(fits[0], X_test=X_test, y_test=y_test, controls=0, other_models={'a': 1})
    with pytest.raises(ValueError, match='reference'):
        RuleCard.from_model(fits[0], other_models=fits[1:])


def test_bad_input(tree, wine):
    X_train, y_train, X_test, y_test = wine
    with pytest.raises(ValueError, match='without their samples'):
        RuleCard.from_model(tree, y_test=y_test)
    with pytest.raises(ValueError):
        RuleCard.from_model(tree, X_test=X_test, y_test=y_test[:-1])
    with pytest.raises(ValueError, match='controls'):
        RuleCard.from_model(tree, X_test=X_test, y_test=y_test, controls=-1)
    with pytest.raises(ValueError, match='random_terms'):
        RuleCard.from_model(tree, X_test=X_test, y_test=y_test, random_terms='other')
    with pytest.raises(TypeError):
        RuleCard.from_model(object())


def test_card_of_a_surrogate_keeps_its_record():
    X, y = load_breast_cancer(return_X_y=True)
    X = X[:, :8]
    black_box = RandomForestClassifier(n_estimators=30, random_state=0).fit(X[:400], y[:400])
    surrogate = ex_fuzzy.fit_rule_surrogate(black_box, X[:400], learner=DecisionTreeClassifier(max_depth=3),
                                            random_state=0)
    card = RuleCard.from_model(surrogate, X[:400], black_box.predict(X[:400]), X[400:], y[400:], controls=2,
                               random_state=0)
    build = card['build']
    assert build['surrogate']['record']['black_box'].endswith('RandomForestClassifier')
    assert build['surrogate']['fidelity']['holdout']['agreement'] > 0.7
    assert build['learner'] == 'sklearn.tree._classes.DecisionTreeClassifier'
    assert rule_card.SURROGATE_SCOPE in card['claim_scope']['statement']
    assert 'Surrogate of' in card.to_markdown() and 'fidelity on' in card.to_markdown()


def test_card_of_native_learners(wine):
    X_train, y_train, X_test, y_test = wine
    ferl = ex_fuzzy.FERL(random_state=0).fit(X_train, y_train)
    card = RuleCard.from_model(ferl, X_train, y_train, X_test, y_test, controls=2, random_state=0)
    assert card['build']['learner'].endswith('FERL') and card['model']['terms'] == 'fuzzy'
    assert card['adequacy']['predictive']['test']['accuracy'] == pytest.approx(np.mean(ferl.predict(X_test) == y_test))
    random = card['controls']['random_rule_base']
    assert random['n'] == 2 and random['vocabulary']['n_conditions_new'] > 0
    assert random['terms'].startswith('fuzzy quantile partitions')
    own = RuleCard.from_model(ferl, X_test=X_test, y_test=y_test, controls=2, random_state=0, random_terms='model')
    assert own['controls']['random_rule_base']['vocabulary']['n_conditions_new'] == 0
    np.testing.assert_allclose(card.load_model().predict_proba(X_test), ferl.predict_proba(X_test), atol=1e-12)

    mined = ex_fuzzy.FuzzyRulesClassifier(n_gen=5, pop_size=10, random_state=0).fit(X_train, y_train)
    card = RuleCard.from_model(mined, X_train, y_train, X_test, y_test, controls=2, random_state=0)
    assert card['build']['learner'].endswith('FuzzyRulesClassifier')
    assert card['model']['size']['n_rules'] == ri.as_rule_classifier(mined).complexity()['n_rules']
    RuleCard.from_json(card.to_json()).to_html()


def test_exported_at_the_top_level():
    assert ex_fuzzy.RuleCard is RuleCard

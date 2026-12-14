"""Rule text is parsed on whole keywords and works without consequent headers."""
import numpy as np
import pytest

from ex_fuzzy import fuzzy_sets as fs
from ex_fuzzy import persistence
from ex_fuzzy import rules
from ex_fuzzy import utils


def _variables():
    X = np.repeat(np.linspace(0.0, 1.0, 20)[:, None], 3, axis=1)
    variables = utils.construct_partitions(X, fs.FUZZY_SETS.t1, detect_categorical=False)
    for variable, name in zip(variables, ['DISTANCE', 'WITHIN', 'BANDWIDTH']):
        variable.name = name
        variable[2].name = 'Very High'
    return variables


def test_keywords_inside_names_round_trip():
    variables = _variables()
    first = rules.RuleSimple([0, -1, 2])
    second = rules.RuleSimple([-1, 1, -1])
    first.score, first.accuracy = 0.5, 0.75
    second.score, second.accuracy = 0.25, 0.5
    master = rules.MasterRuleBase([rules.RuleBaseT1(variables, [first]),
                                   rules.RuleBaseT1(variables, [second])], ['first', 'second'])
    text = master.print_rules(return_rules=True, bootstrap_results=False)

    loaded = persistence.load_fuzzy_rules(text, variables)
    assert [rule.antecedents for rule in loaded.get_rules()] == [[0, -1, 2], [-1, 1, -1]]
    assert loaded.get_consequents() == [0, 1]
    assert loaded.get_consequents_names() == ['first', 'second']
    assert [rule.score for rule in loaded.get_rules()] == [0.5, 0.25]
    assert [rule.accuracy for rule in loaded.get_rules()] == [0.75, 0.5]


def test_rules_without_headers_form_one_rule_base():
    text = 'IF DISTANCE IS Low AND WITHIN IS Very High (MOD Very) WITH DS 0.4, ACC 0.9\n'
    loaded = persistence.load_fuzzy_rules(text, _variables())
    assert len(loaded) == 1
    rule = loaded.get_rules()[0]
    assert rule.antecedents == [0, 2, -1] and rule.accuracy == 0.9 and rule.score == 0.4
    np.testing.assert_array_equal(rule.modifiers, [1.0, 2.0, 1.0])
    assert loaded.get_consequents_names() == [0]


def test_rules_without_statistics_round_trip():
    variables = _variables()
    with_accuracy = rules.RuleSimple([0, -1, 2])
    with_accuracy.accuracy = 0.75
    plain = rules.RuleSimple([-1, 1, -1])
    master = rules.MasterRuleBase([rules.RuleBaseT1(variables, [with_accuracy]),
                                   rules.RuleBaseT1(variables, [plain])], ['a', 'b'])
    text = master.print_rules(return_rules=True, bootstrap_results=False)
    assert 'WITH ACC 0.75' in text and 'WITH DS' not in text

    loaded = persistence.load_fuzzy_rules(text, variables)
    first, second = loaded.get_rules()
    assert first.antecedents == [0, -1, 2] and first.accuracy == 0.75 and not hasattr(first, 'score')
    assert second.antecedents == [-1, 1, -1] and not hasattr(second, 'score') and not hasattr(second, 'accuracy')
    assert loaded.get_consequents() == [0, 1] and loaded.ds_mode == 0


def test_then_clause_is_ignored_and_statistics_parse_in_any_order():
    variables = _variables()
    text = ('Rules for consequent: x\n'
            '----------------\n'
            'IF DISTANCE IS Low THEN consequent vl is 0\n'
            'IF WITHIN IS Very High WITH WGHT 0.5, DS 0.25 Confidence Interval: [0.1 0.2]\n')
    loaded = persistence.load_fuzzy_rules(text, variables)
    first, second = loaded.get_rules()
    assert first.antecedents == [0, -1, -1] and not hasattr(first, 'score')
    assert second.antecedents == [-1, 2, -1] and second.score == 0.25 and second.weight == 0.5
    assert loaded.ds_mode == 2 and loaded.get_consequents_names() == ['x']


# ------------------------------------------------------------------------------------------------ ordinal switch
def _compound_variables():
    """x: three terms and the compound ``Ends`` (low or high), without ordinal conditions; z: two terms."""
    x = fs.fuzzyVariable('x', [fs.FS('Low', [0, 0, 1, 2], [0, 10]), fs.FS('Medium', [1, 2, 4, 5], [0, 10]),
                               fs.FS('High', [4, 5, 10, 10], [0, 10])], compound_terms=[('Ends', [0, 2])])
    z = fs.fuzzyVariable('z', [fs.FS('A', [0, 0, 1, 2], [0, 10]), fs.FS('B', [1, 2, 10, 10], [0, 10])])
    return [x, z]


COMPOUND_RULE = 'IF x IS Ends WITH DS 0.5\n'
ORDINAL_RULE = 'IF x IS at least Medium WITH DS 0.6\n'
HEADER = 'Rules for consequent: {}\n----------------\n'


def _printed(master):
    return master.print_rules(return_rules=True, bootstrap_results=False)


def _conditions(text):
    return sorted(line.strip() for line in text.splitlines() if line.startswith('IF'))


def _by_hand(variables, codes_per_class, scores):
    """The model of these codes built without the loader (rules of one class each)."""
    bases = []
    for k, (codes, score) in enumerate(zip(codes_per_class, scores)):
        rule = rules.RuleSimple(codes, consequent=k)
        rule.score = score
        bases.append(rules.RuleBaseT1(variables, [rule]))
    return rules.MasterRuleBase(bases, ['p', 'q'])


class TestOrdinalSwitchInTheText:
    """A compound code read before the variable is given its ordinal conditions means what its text says."""

    X = np.linspace(0.0, 10.0, 41)[:, None] * np.array([[1.0, 0.0]]) + np.array([[0.0, 3.0]])

    @pytest.mark.parametrize('rule_format', ['dense', 'sparse'])
    @pytest.mark.parametrize('order', ['compound first', 'ordinal first'])
    def test_one_class_both_orders_keep_both_rules(self, order, rule_format):
        text = HEADER.format('p') + (COMPOUND_RULE + ORDINAL_RULE if order == 'compound first' else ORDINAL_RULE + COMPOUND_RULE)
        loaded = persistence.load_fuzzy_rules(text, _compound_variables(), rule_format=rule_format)
        assert len(loaded.get_rules()) == 2  # the rule of the compound was dropped as a repetition of the other
        x = loaded.antecedents[0]
        assert x.ordinal
        codes = {rule.score: rule[0] for rule in loaded.get_rules()}
        assert codes == {0.5: x.condition_code('any_of', 'Ends'), 0.6: x.condition_code('at_least', 1)}
        assert _conditions(_printed(loaded)) == _conditions(text)

    @pytest.mark.parametrize('rule_format', ['dense', 'sparse'])
    def test_the_rules_of_earlier_classes_are_recoded_too(self, rule_format):
        # The compound rule belongs to a class whose rule base is built before the ordinal rule is read.
        text = HEADER.format('p') + COMPOUND_RULE + HEADER.format('q') + ORDINAL_RULE
        loaded = persistence.load_fuzzy_rules(text, _compound_variables(), rule_format=rule_format)
        x = loaded.antecedents[0]
        first, second = loaded.get_rules()
        assert first[0] == x.condition_code('any_of', 'Ends') and second[0] == x.condition_code('at_least', 1)
        assert all(rule_base.antecedents is loaded.rule_bases[0].antecedents for rule_base in loaded.rule_bases)
        assert _conditions(_printed(loaded)) == _conditions(text)

    @pytest.mark.parametrize('rule_format', ['dense', 'sparse'])
    def test_other_conditions_and_modifiers_of_the_rules_read_before_are_kept(self, rule_format):
        text = (HEADER.format('p') + 'IF x IS Ends AND z IS B WITH DS 0.5\nIF x IS Medium (MOD Very) AND z IS A WITH DS 0.4\n'
                + 'IF z IS B WITH DS 0.3\n' + HEADER.format('q') + 'IF x IS Ends WITH DS 0.7\n'
                + 'IF x IS at most Medium AND z IS A WITH DS 0.6\nIF x IS at least Medium WITH DS 0.2\n')
        loaded = persistence.load_fuzzy_rules(text, _compound_variables(), rule_format=rule_format)
        x = loaded.antecedents[0]
        ends = x.condition_code('any_of', 'Ends')
        assert [list(rule.antecedents) for rule in loaded.get_rules()] == [
            [ends, 1], [1, 0], [-1, 1], [ends, -1], [x.condition_code('at_most', 1), 0], [x.condition_code('at_least', 1), -1]]
        assert loaded.get_rules()[1].modifiers[0] == 2.0
        assert _conditions(_printed(loaded)) == _conditions(text)

    @pytest.mark.parametrize('rule_format', ['dense', 'sparse'])
    @pytest.mark.parametrize('compound_class_first', [True, False])
    def test_both_orders_predict_as_the_model_built_by_hand(self, compound_class_first, rule_format):
        compound, ordinal = HEADER.format('p') + COMPOUND_RULE, HEADER.format('q') + ORDINAL_RULE
        text = compound + ordinal if compound_class_first else ordinal + compound
        loaded = persistence.load_fuzzy_rules(text, _compound_variables(), rule_format=rule_format)
        x = loaded.antecedents[0]
        by_hand = _by_hand(loaded.antecedents, [[x.condition_code('any_of', 'Ends'), -1], [x.condition_code('at_least', 1), -1]],
                           [0.5, 0.6])
        predicted = np.array(loaded.get_consequents_names())[loaded.winning_rule_predict(self.X)]
        expected = np.array(['p', 'q'])[by_hand.winning_rule_predict(self.X)]
        assert np.array_equal(predicted, expected)
        assert set(predicted) == {'p', 'q'}  # both rules win somewhere: the model tells the codes apart

    def test_printing_the_loaded_model_and_loading_it_again_changes_nothing(self):
        variables = _compound_variables()
        for text in (HEADER.format('p') + COMPOUND_RULE + ORDINAL_RULE,
                     HEADER.format('p') + COMPOUND_RULE + HEADER.format('q') + ORDINAL_RULE):
            loaded = persistence.load_fuzzy_rules(text, variables)
            printed = _printed(loaded)
            assert _conditions(printed) == _conditions(text)  # the model reads as the text it was loaded from
            for given in (variables, loaded.antecedents):  # the original variables, and the loaded ones
                again = persistence.load_fuzzy_rules(printed, given)
                assert _printed(again) == printed
                assert [list(rule.antecedents) for rule in again.get_rules()] == [list(rule.antecedents) for rule in loaded.get_rules()]
                assert np.array_equal(again.winning_rule_predict(self.X), loaded.winning_rule_predict(self.X))
        assert not variables[0].ordinal  # the caller's variables are not changed

    def test_a_text_without_ordinal_conditions_keeps_its_codes(self):
        text = HEADER.format('p') + COMPOUND_RULE + 'IF x IS Medium AND z IS B WITH DS 0.4\n' + HEADER.format('q') + 'IF z IS A WITH DS 0.1\n'
        variables = _compound_variables()
        loaded = persistence.load_fuzzy_rules(text, variables)
        assert not loaded.antecedents[0].ordinal and loaded.antecedents[0] is variables[0]
        assert [list(rule.antecedents) for rule in loaded.get_rules()] == [[3, -1], [1, 1], [-1, 0]]

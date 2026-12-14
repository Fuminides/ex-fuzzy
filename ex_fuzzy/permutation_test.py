"""
Permutation tests of a fitted classifier and of each rule of a fitted rule base, after Ojala and Garriga.

Every test here keeps the fitted model fixed and permutes the data it is evaluated on:

- label tests permute the labels: is the model's agreement with the labels better than chance?
- column tests permute every feature independently within each class (Ojala and Garriga's second test): does
  the model use dependencies between features, beyond each feature's distribution within the class?

A fixed model is a valid test only on data it was not fitted on. On its own training data the search that
fitted the model is not accounted for, and the p-values are far too small: a learner fitted to random labels
passes them too. Ojala and Garriga's tests refit the learner on every permutation; for rule models,
``ex_fuzzy.rule_protocol.label_null_report`` does that for the rules.

@authors:
    - Javier Fumanal Idocin

@references:
    - Permutation Tests for studying Classifier Performance, Ojala, M., Garriga, G. C. (2010) JMLR
"""

import numpy as np
import pandas as pd

from sklearn.base import ClassifierMixin

from . import rules

class classifierWrapper(ClassifierMixin):

    def __init__(self, classifier: rules.MasterRuleBase, nrule:int):
        """
        Creates a classifier wrapper for the given rule in a rule-based classifier.

        Args:
            classifier: rule-based classifier to evaluate.
            nrule: rule to evaluate.
        """
        self.classifier = classifier
        self.nrule = nrule
    

    def predict(self, X: np.array):
        """
        Predicts the labels of the given data using the rule-based classifier.

        Args:
            X: data to evaluate.

        Returns:
            predicted labels.
        """
        winning_rule_preds, _winning_association_degrees = self.classifier._winning_rules(X)

        return winning_rule_preds == self.nrule


def _aux_ova_rule_classifier(classifier: rules.MasterRuleBase, nrule:int, labels: np.array):
    """
    Formats the data to the OVA format and creates a classifier wrapper for the given rule in a rule-based classifier.

    Args:
        classifier: rule-based classifier to evaluate.
        nrule: rule to evaluate.
        labels: labels to evaluate.

    Returns:
        an object of the sklearn classifier class.
    """
    ruleOVA_classifier = classifierWrapper(classifier, nrule)
    rules_consequents = classifier.get_consequents()

    new_labels = labels == rules_consequents[nrule]

    return ruleOVA_classifier, new_labels
    

def permutation_p_compute(error_rates: np.array, og_error_rate: float):
    """
    Function to compute the p-value of a permutation test.

    Args:
        true_values: list of true values of the test.
        error_rates: list of error rates of the test.
        og_error_rate: original error rate of the test.

    Returns:
        p-value of the permutation test.
    """
    # Ties count as at least as extreme as the original, which keeps the p-value valid.
    sum_random_victories = error_rates <= og_error_rate
    p_value = (np.sum(sum_random_victories)+1) / (len(error_rates)+1)

    return p_value


_PREDICTION_METHODS = ('predict', '__call__', 'winning_rule_predict', '_winning_rules', 'compute_firing_strengths',
                       'compute_association_degrees')


def _is_plain_rule_base(classifier) -> bool:
    """
    True for a :class:`rules.MasterRuleBase` that predicts as the library does: the same data always gets the same
    prediction, so one prediction can stand for the r of ``estimate_og_error_rate`` and the later ones. Any other
    classifier, or a rule base that changes how it predicts, keeps predicting once per use.
    """
    return (isinstance(classifier, rules.MasterRuleBase)
            and all(getattr(type(classifier), name) is getattr(rules.MasterRuleBase, name)
                    and name not in vars(classifier) for name in _PREDICTION_METHODS))


def _og_error_rate_of(predictions: np.array, labels: np.array, r: int):
    """
    What :func:`estimate_og_error_rate` returns for a classifier that predicts ``predictions`` every time: the
    mean of r equal error rates. The mean of r copies of a number is not always that number (the last bit can
    differ) and the p-value counts ties, so it is computed as before.
    """
    repeats = range(r)
    og_error_rates = []
    if len(repeats) > 0:
        error_rate = np.mean(predictions != labels)
        og_error_rates = [error_rate for _ in repeats]

    return np.mean(og_error_rates)


def estimate_og_error_rate(classifier, X: np.array, labels: np.array, r:int=10):
    """
    Function to estimate the original error rate of a classifier.

    Args:
        classifier: classifier to evaluate.
        X: data to evaluate.
        labels: labels to evaluate.

    Returns:
        original error rate of the classifier.
    """
    og_error_rates = []
    for _ in range(r): 
        og_error_rate0 = np.mean(classifier.predict(X) != labels)
        og_error_rates.append(og_error_rate0)

    og_error_rate = np.mean(og_error_rates)

    return og_error_rate


def _permute_within_classes(X: np.array, groups: np.array, rng: np.random.Generator) -> np.array:
    """``X`` with every column permuted independently within each group of rows."""
    permuted = np.array(X, copy=True)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        for column in range(permuted.shape[1]):
            permuted[rows, column] = permuted[rows[rng.permutation(len(rows))], column]
    return permuted


def permutation_labels_test(classifier, X, labels, k=100, r=10, random_state=None):
    """
    Label permutation test of a fitted classifier: is its error below that of the same predictions against
    permuted labels? The model is not refitted, so use data it was not fitted on (see the module docstring).

    Args:
        classifier: classifier to evaluate.
        X: data to evaluate.
        labels: labels to evaluate.
        k: number of permutations to perform.
        r: number of repetitions to estimate the original error rate.
        random_state: seed of the permutations.

    Returns:
        p-value of the permutation test.
    """
    rng = np.random.default_rng(random_state)
    error_rates = []
    if _is_plain_rule_base(classifier):
        og_predictions = classifier.predict(X)
        og_error_rate = _og_error_rate_of(og_predictions, labels, r)
    else:
        og_error_rate = estimate_og_error_rate(classifier, X, labels, r=r)
        og_predictions = classifier.predict(X)

    for i in range(k):
        permuted_labels = rng.permutation(labels)
        permuted_error_rate = np.mean(permuted_labels != og_predictions)
        error_rates.append(permuted_error_rate)

    return permutation_p_compute(np.array(error_rates), og_error_rate)


def permute_columns_class_test(classifier, X:np.array, labels:np.array, k:int=100, r:int=10, random_state=None):
    """
    Ojala and Garriga's second test for a fitted classifier: every feature is permuted independently within each
    class, which keeps each feature's distribution in the class and breaks the dependencies between features. A
    small p-value says the model's error depends on those dependencies. The model is not refitted, so use data it
    was not fitted on (see the module docstring).

    Args:
        classifier: classifier to evaluate.
        X: data to evaluate.
        labels: labels to evaluate.
        k: number of permutations to perform.
        r: number of repetitions to estimate the original error rate.
        random_state: seed of the permutations.

    Returns:
        p-value of the permutation test.
    """
    rng = np.random.default_rng(random_state)
    labels = np.asarray(labels)
    error_rates = []
    if _is_plain_rule_base(classifier):
        og_error_rate = _og_error_rate_of(classifier.predict(X), labels, r)
    else:
        og_error_rate = estimate_og_error_rate(classifier, X, labels, r=r)

    for i in range(k):
        permuted_X = _permute_within_classes(X, labels, rng)
        error_rates.append(np.mean(classifier.predict(permuted_X) != labels))

    return permutation_p_compute(np.array(error_rates), og_error_rate)


def rulewise_label_permutation_test(classifier: rules.MasterRuleBase, X: np.array, labels: np.array, k:int=100,
                                    r:int=10, random_state=None):
    """
    Label permutation test of every rule of a fitted rule base, each as a one-vs-all classifier (does the rule
    win exactly on the samples of its class?). Stores the p-value in each rule's ``p_value_class_structure``.
    The rules are not refitted, so use data they were not fitted on (see the module docstring).

    Args:
        classifier: rule base to evaluate.
        X: data to evaluate.
        labels: labels to evaluate.
        k: number of permutations to perform.
        r: number of repetitions to estimate the original error rate.
        random_state: seed of the permutations.
    """
    rng = np.random.default_rng(random_state)
    plain = _is_plain_rule_base(classifier)
    winners = None
    for ix_rule, rule in enumerate(classifier.get_rules()):
        error_rates = []
        ruleOVA_classifier, new_labels = _aux_ova_rule_classifier(classifier, ix_rule, labels)
        if plain:
            if winners is None:
                winners = classifier._winning_rules(X)[0]  # the winners do not depend on the rule
            og_predictions = winners == ix_rule
            og_error_rate = _og_error_rate_of(og_predictions, new_labels, r)
        else:
            og_error_rate = estimate_og_error_rate(ruleOVA_classifier, X, new_labels, r=r)
            og_predictions = ruleOVA_classifier.predict(X)

        for i in range(k):
            permuted_labels = rng.permutation(new_labels)
            error_rates.append(np.mean(permuted_labels != og_predictions))

        rule.p_value_class_structure = permutation_p_compute(np.array(error_rates), og_error_rate)


def rulewise_column_permutation_test(classifier: rules.MasterRuleBase, X: np.array, labels: np.array, k:int=100,
                                     r:int=10, random_state=None):
    """
    Ojala and Garriga's second test for every rule of a fitted rule base, each as a one-vs-all classifier: every
    feature is permuted independently within the rule's class and within the rest. Stores the p-value in each
    rule's ``p_value_feature_coalitions``. The rules are not refitted, so use data they were not fitted on (see
    the module docstring).

    Args:
        classifier: rule base to evaluate.
        X: data to evaluate.
        labels: labels to evaluate.
        k: number of permutations to perform.
        r: number of repetitions to estimate the original error rate.
        random_state: seed of the permutations.
    """
    rng = np.random.default_rng(random_state)
    plain = _is_plain_rule_base(classifier)
    winners = None
    for ix_rule, rule in enumerate(classifier.get_rules()):
        error_rates = []
        ruleOVA_classifier, new_labels = _aux_ova_rule_classifier(classifier, ix_rule, labels)
        if plain:
            if winners is None:
                winners = classifier._winning_rules(X)[0]  # the winners do not depend on the rule
            og_error_rate = _og_error_rate_of(winners == ix_rule, new_labels, r)
        else:
            og_error_rate = estimate_og_error_rate(ruleOVA_classifier, X, new_labels, r=r)

        for i in range(k):
            permuted_X = _permute_within_classes(X, new_labels, rng)
            error_rates.append(np.mean(ruleOVA_classifier.predict(permuted_X) != new_labels))

        rule.p_value_feature_coalitions = permutation_p_compute(np.array(error_rates), og_error_rate)

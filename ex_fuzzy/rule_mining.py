"""
Fuzzy Rule Mining Module for Ex-Fuzzy Library

This module provides comprehensive fuzzy rule mining capabilities for extracting meaningful
rules from datasets using support-based itemset mining algorithms. It implements efficient
algorithms for discovering frequent fuzzy patterns and generating fuzzy association rules.

Main Components:
    - Itemset mining: Discovery of frequent fuzzy itemsets using support thresholds
    - Rule generation: Conversion of frequent itemsets into fuzzy association rules
    - Support calculation: Efficient computation of fuzzy support measures
    - Rule filtering: Quality-based filtering of discovered rules
    - Integration with evolutionary algorithms: Compatibility with genetic optimization

Key Features:
    - Support-based fuzzy itemset mining with configurable thresholds
    - Efficient combination generation for large datasets
    - Integration with fuzzy variable definitions
    - Support for both Type-1 and Type-2 fuzzy systems
    - Scalable algorithms for large rule bases
    - Direct integration with evolutionary optimization workflows

The module is designed to work seamlessly with the evolutionary_fit module to provide
a complete pipeline from rule discovery to rule optimization, enabling the creation
of high-quality fuzzy rule-based classifiers from data.
"""
import typing
from itertools import product, combinations

import pandas as pd
import numpy as np

from . import rules as rl
from . import fuzzy_sets as fs
from . import utils


def _as_array(data) -> np.ndarray:
    """Return the sample matrix of a DataFrame or array-like as a NumPy array."""
    return data.values if hasattr(data, 'values') else np.asarray(data)


def _generate_combinations(lists: list, k: int) -> typing.Iterator:
    """
    Generate all the combinations between elements of different lists of length k without repeting elements of the same list.

    Args:
        lists: list of lists.
        k: integer with the length of the combinations.

    Returns:
        a list with all the combinations.
    """
    # Get all combinations of elements for k
    all_combs = combinations(np.arange(len(lists)), k)
    
    # For those elements, get the cartesian product between them
    for comb in all_combs:
        selected_lists = [lists[x] for x in comb]
        all_combinations = product(*selected_lists)

        # Add them to the global combination list
        yield all_combinations


def rule_search(data: pd.DataFrame, fuzzy_variables: dict[fs.fuzzyVariable], support_threshold:float=0.05, max_depth:int=None) -> list:
    """
    Computes the apriori algorithm for the given dataframe and threshold the support.
    
    The min t-norm support of an itemset cannot exceed the support of any of its
    subsets, so only the extensions of frequent itemsets are evaluated (Apriori).
    The itemsets found, and their order, are those of the exhaustive enumeration.

    Args:
        data: Dataframe of shape: samples x features
        fuzzy_variables: list with the fuzzy variable of each feature.
        support_threshold: minimum support to consider frequent an itemset.
        max_depth: maximum number of items per itemset. Defaults to the number of features.

    Returns:
        all the frequent itemsets as a list of tuples of (feature, linguistic label) pairs.
    """
    return _rule_search(data, fuzzy_variables, support_threshold, max_depth)[0]


#: Elements of the per-sample minima kept for the frequent itemsets of one level; the parents beyond that are rebuilt.
_MINIMA_ELEMENTS = 1 << 25


def _rule_search(data, fuzzy_variables, support_threshold, max_depth, memberships=None):
    """
    :func:`rule_search`, which also returns the support of each frequent itemset (a list parallel to the itemsets).

    ``memberships`` are those of the fuzzy variables on the rows of ``data``, if the caller has them already.
    """
    values = _as_array(data)
    if memberships is None:
        memberships = [fuzzy_variables[ix](values[:, ix]) for ix in range(values.shape[1])]

    if max_depth is None:
        max_depth = data.shape[1]

    # One C-contiguous (labels, samples, ...) table per variable: its rows are the items' memberships.
    tables = [np.ascontiguousarray(np.asarray(variable_memberships)) for variable_memberships in memberships]
    n_labels = [len(fuzzy_variable) for fuzzy_variable in fuzzy_variables]

    def means(block):
        # The minimum t-norm per sample is taken already: this is the mean over the samples and any interval or
        # alpha-cut axes of Type-2 memberships, one row of the block per itemset.
        return _row_means(block.reshape(len(block), -1))

    def enumeration_order(entry):
        # The exhaustive enumeration lists itemsets by their features, then by their labels.
        return tuple(feature for feature, _ in entry[0]), tuple(label for _, label in entry[0])

    frequent, frequent_supports, minima = [], [], {}
    for feature, n_terms in enumerate(n_labels):
        if n_terms:
            block = tables[feature][:n_terms]
            for label, value in enumerate(means(block)):
                if value > support_threshold:
                    frequent.append(((feature, label),))
                    frequent_supports.append(value)
                    minima[frequent[-1]] = block[label]
    freq_itemsets, freq_supports = list(frequent), list(frequent_supports)
    for depth in range(2, max_depth + 1):
        known = set(frequent)
        found, stored = [], 0
        for parent in frequent:
            # The minimum of a parent's items per sample; rebuilt from the items when it was not kept.
            parent_minimum = minima.get(parent)
            if parent_minimum is None:
                parent_minimum = np.min(np.stack([tables[feature][label] for feature, label in parent]), axis=0)
            for feature in range(parent[-1][0] + 1, len(n_labels)):
                labels = [label for label in range(n_labels[feature])
                          if all(parent[:index] + parent[index + 1:] + ((feature, label),) in known
                                 for index in range(len(parent)))]
                if not labels:
                    continue
                if tables[feature].shape[1:] != parent_minimum.shape:
                    np.stack([parent_minimum, tables[feature][0]])      # variables of other shapes: the error it always raised
                # All the extensions of the parent by this feature at once: a minimum is exact in any order, so
                # extending the parent's minimum equals the minimum over the stack of the whole itemset.
                items = tables[feature][:len(labels)] if len(labels) == n_labels[feature] else tables[feature][labels]
                block = np.minimum(parent_minimum, items)
                keep = depth < max_depth and stored + block.size <= _MINIMA_ELEMENTS
                kept_any = False
                for label, value, minimum in zip(labels, means(block), block):
                    if value > support_threshold:
                        found.append((parent + ((feature, label),), value, minimum if keep else None))
                        kept_any = True
                if keep and kept_any:
                    stored += block.size
        found.sort(key=enumeration_order)
        if not found:
            break
        frequent = [entry[0] for entry in found]
        freq_itemsets.extend(frequent)
        freq_supports.extend(entry[1] for entry in found)
        minima = {itemset: minimum for itemset, _, minimum in found if minimum is not None}

    return freq_itemsets, freq_supports


def generate_rules_from_itemsets(itemsets:list, nAnts:int) -> list[rl.RuleSimple]:
    """
    Given a list of itemsets, it creates the rules for each one and returns a list of rules containing them.

    Args:
        itemsets: list of tuple (antecedent, linguistic variable value)
        nAnts: number of possible antecedents.

    Returns:
        the rules for ech itemset.
    """
    rules = []
    for itemset in itemsets:
        template = [-1] * nAnts
        for ant, vl in itemset:
            template[ant] = vl

        rule = rl.RuleSimple(template)
        rules.append(rule)

    return rules


def mine_rulebase_support(x: pd.DataFrame, fuzzy_variables:list[fs.fuzzyVariable], support_threshold:float=0.05, max_depth:int=3) -> rl.RuleBase:
    """
    Search the data for associations that are frequent given a list of fuzzy variables for each antecedent.

    Args:
        x: the data to mine. Dims: samples x features.
        fuzzy_variables: list of the fuzzy variables for each of the input variables.
        support_threshold: minimum threshold to decide if prune or not the rule.
        max_depth: maximum number of antecedents per rule.

    Returns:
        a rulebase object with the rules denoted as good.
    """
    
    return _mine_class_rulebase(x, fuzzy_variables, support_threshold, max_depth)[0]


def _mine_class_rulebase(x, fuzzy_variables, support_threshold, max_depth, memberships=None):
    """
    :func:`mine_rulebase_support`, which also returns the support of each rule of the rule base on ``x``.

    The supports are ``None`` when the rule base does not hold one rule per itemset. ``memberships`` are those of the
    fuzzy variables on the rows of ``x``, if the caller has them already.
    """
    freq_itemsets, freq_supports = _rule_search(x, fuzzy_variables, support_threshold, max_depth, memberships)
    rule_list = generate_rules_from_itemsets(freq_itemsets, len(fuzzy_variables))

    fuzzy_type = fuzzy_variables[0].fs_type

    if fuzzy_type == fs.FUZZY_SETS.t1:
        rule_base = rl.RuleBaseT1(fuzzy_variables, rule_list)
    elif fuzzy_type == fs.FUZZY_SETS.t2:
        rule_base = rl.RuleBaseT2(fuzzy_variables, rule_list)
    else:
        rule_base = rl.RuleBaseGT2(fuzzy_variables, rule_list)

    # Duplicates are dropped keeping the first of each; equal lengths mean none was, so the rules keep the itemsets' order.
    return rule_base, (freq_supports if len(rule_base) == len(freq_supports) else None)


def prune_rules_confidence_lift(x: pd.DataFrame, y:np.array, rules: rl.MasterRuleBase, fuzzy_variables: list[fs.fuzzyVariable], confidence_threshold:float=0.5, 
                                lift_threshold:float=1.05):
    """
    Removes the rules from the rule base that do not meet a minimum value for confidence and lift measures.

    Confidence is the ratio of rules that have a particular antecedent and consequent, and those that only have the antecedent.
    Lift is ratio between confidence and expected confidence, which is the percentage of class samples in the original data.

    Args:
        x: data to mine. samples x features.
        y: class vector, as indexes of the rule bases in the master rule base (0 for the first rule base, and so on).
        rules: MasterRuleBase object with the rules to prune.
        fuzzy_variables: a list of the fuzzy variables per antecedent.
        confidence_threshold: minimum confidence required to the rules.
        lift_threshold: minimum lift required to the rules.
    """
    _prune_rules(x, y, rules, fuzzy_variables, confidence_threshold, lift_threshold)


#: Elements of the ``(rules, conditions, samples)`` block whose minimum is taken at once.
_BLOCK_ELEMENTS = 1 << 22
#: A row of a C-contiguous array is certain to be summed like a vector up to this many values (NumPy's reduction buffer).
_ROW_BUFFER = 8192
_ROWS_AS_VECTORS = None


def _rows_as_vectors() -> bool:
    """Whether this NumPy sums every row of a C-contiguous array like a vector, however long (it does from NumPy 2.3)."""
    global _ROWS_AS_VECTORS
    if _ROWS_AS_VECTORS is None:
        probe = np.random.default_rng(0).random((6, 3 * _ROW_BUFFER + 7))
        _ROWS_AS_VECTORS = all(
            np.array_equal(np.mean(rows, axis=1), [np.mean(row) for row in rows])
            for rows in (probe, probe[:, :_ROW_BUFFER + 1].copy(), probe[:, :2 * _ROW_BUFFER + 5].copy(),
                         probe.astype(np.float32)))
    return _ROWS_AS_VECTORS


def _row_means(rows: np.ndarray) -> np.ndarray:
    """The mean of each row of a C-contiguous array, as the mean of that row alone would be."""
    if rows.shape[1] <= _ROW_BUFFER or _rows_as_vectors():
        return np.mean(rows, axis=1)
    return np.array([np.mean(row) for row in rows], dtype=rows.dtype)


def _prune_rules(x, y, rules, fuzzy_variables, confidence_threshold, lift_threshold, class_supports=None,
                 all_memberships=None):
    """
    :func:`prune_rules_confidence_lift`, given the support of each rule on its own class when the mining knows it.

    ``class_supports[ix]`` is, for the rules of rule base ``ix`` (or ``None``), the support that :func:`rule_search`
    computed for their itemsets on the class's samples: for Type-1 sets that is the class support computed here.
    ``all_memberships`` are those of the fuzzy variables on all the rows of ``x``, if the caller has them already
    (the list is emptied: the memberships are taken over).
    """
    x_values = _as_array(x)
    y = np.asarray(y)
    # Memberships of every sample to every linguistic label, computed once per
    # variable instead of once per rule and antecedent. Fuzzy variables are
    # aligned with the columns, so antecedent zx reads column zx. Interval and
    # alpha-cut memberships are summarised by their mean.
    memberships = []
    for zx, fuzzy_variable in enumerate(fuzzy_variables):
        if all_memberships is None:
            variable_memberships = np.asarray(fuzzy_variable(x_values[:, zx]))
        else:                                              # taken over: the caller's list does not keep a second copy
            variable_memberships, all_memberships[zx] = np.asarray(all_memberships[zx]), None
        if variable_memberships.ndim > 2:
            variable_memberships = np.mean(variable_memberships, axis=tuple(range(2, variable_memberships.ndim)))
        memberships.append(variable_memberships)
    table, memberships = _membership_table(memberships)

    for ix, rule_base in enumerate(rules):
        class_samples = np.equal(y, ix)
        class_prior = np.mean(class_samples)
        given = None if class_supports is None else class_supports[ix]
        supports = None if table is None else _batched_supports(rule_base, memberships, table, class_samples, given)
        if supports is None:
            delete_list = _rules_to_delete_one_by_one(rule_base, memberships, class_samples, class_prior,
                                                      confidence_threshold, lift_threshold)
        else:
            global_support, class_support = supports
            rule_confidence = class_support / global_support
            rule_lift = rule_confidence / class_prior
            delete_list = np.flatnonzero((rule_confidence < confidence_threshold) | (rule_lift < lift_threshold)).tolist()

        rule_base.remove_rules(set(delete_list))


def _rules_to_delete_one_by_one(rule_base, memberships, class_samples, class_prior, confidence_threshold,
                                lift_threshold) -> list:
    """The indexes of the rules to remove, one rule at a time (any dtype or shape of memberships)."""
    delete_list = []
    for jx, rule in enumerate(rule_base):
        antecedents = [(zx, antecedent) for zx, antecedent in enumerate(rule) if antecedent != -1]
        global_membership_array = np.stack(
            [memberships[zx][antecedent] for zx, antecedent in antecedents], axis=1)
        class_samples_membership_array = global_membership_array[class_samples]

        # Compute rule confidence
        global_support = np.mean(np.min(global_membership_array, axis=1), axis=0)
        class_support = np.mean(np.min(class_samples_membership_array, axis=1), axis=0)

        rule_confidence = class_support / global_support
        rule_lift = rule_confidence / class_prior

        if rule_confidence < confidence_threshold or rule_lift < lift_threshold:
            delete_list.append(jx)
    return delete_list


def _membership_table(memberships: list) -> tuple:
    """
    All the memberships as one ``(labels, samples)`` table, and the variables' memberships as views of it.

    ``(None, memberships)`` when they are not all two-dimensional ``float64`` arrays over the same samples: the
    batched supports below are exact for that case only.
    """
    shapes = {m.shape[1] for m in memberships if m.ndim == 2}
    if (not memberships or len(shapes) != 1 or any(m.ndim != 2 or m.dtype != np.float64 for m in memberships)):
        return None, memberships
    table = np.empty((sum(len(m) for m in memberships), shapes.pop()))
    views, first = [], 0
    for ix, variable_memberships in enumerate(memberships):
        views.append(table[first:first + len(variable_memberships)])
        views[-1][:] = variable_memberships
        memberships[ix] = None                              # the table holds them now
        first += len(variable_memberships)
    return table, views


def _batched_supports(rule_base, memberships, table, class_samples, class_supports):
    """
    Global and class support of every rule of a rule base, or ``None`` when a rule needs the one-by-one route.

    Rules of equal length are taken together: their memberships are gathered as ``(rules, conditions, samples)``,
    the minimum over the conditions is taken, and the mean over the samples of each row. A row of a C-contiguous
    array is reduced like a vector (see :func:`_row_means`), so each support is the one the rule alone would get.
    """
    first_row = np.cumsum([0] + [len(m) for m in memberships])
    groups = {}
    for jx, rule in enumerate(rule_base):
        rows = []
        for zx, antecedent in enumerate(rule):
            if antecedent != -1:
                if zx >= len(memberships) or not 0 <= antecedent < len(memberships[zx]):
                    return None                             # the one-by-one route raises or wraps as it always did
                rows.append(first_row[zx] + antecedent)
        if not rows:
            return None
        groups.setdefault(len(rows), ([], []))
        groups[len(rows)][0].append(jx)
        groups[len(rows)][1].append(rows)

    n_rules, n_samples = len(rule_base), table.shape[1]
    global_support = np.empty(n_rules)
    if class_supports is not None and np.asarray(class_supports).dtype == np.float64 and len(class_supports) == n_rules:
        class_support = np.asarray(class_supports)
        class_support_given = True
    else:
        class_support = np.empty(n_rules)
        class_support_given = False
    for length, (indexes, rows) in groups.items():
        indexes, rows = np.array(indexes), np.array(rows)
        step = max(1, _BLOCK_ELEMENTS // (length * n_samples)) if n_samples else len(indexes)
        for start in range(0, len(indexes), step):
            block = np.min(table[rows[start:start + step]], axis=1)         # (rules, samples), C-contiguous
            part = indexes[start:start + step]
            global_support[part] = _row_means(block)
            if not class_support_given:
                class_support[part] = _row_means(np.ascontiguousarray(block[:, class_samples]))
    return global_support, class_support


def simple_mine_rulebase(x: pd.DataFrame, fuzzy_type:fs.FUZZY_SETS=fs.FUZZY_SETS.t1, support_threshold:float=0.05, max_depth:int=3) -> rl.RuleBase:
    """
    Search the data for associations that are frequent. Computes the fuzzy variables using a 3 label partition (low, medium, high).

    Args:
        x: the data to mine. Dims: samples x features.
        fuzzy_type: fuzzy type to use.
        support_threshold: minimum threshold to decide if prune or not the rule.
        max_depth: maximum number of antecedents per rule.

    Returns:
        a rulebase object with the rules denoted as good.
    """
    
    precomputed_partitions = utils.construct_partitions(x, fuzzy_type)
    return mine_rulebase_support(x, precomputed_partitions, support_threshold, max_depth)


def multiclass_mine_rulebase(x: pd.DataFrame, y: np.array, fuzzy_variables:list[fs.fuzzyVariable], support_threshold:float=0.05, max_depth:int=3,
                             confidence_threshold:float=0.05, lift_threshold:float=1.05) -> rl.MasterRuleBase:
    """
    Search the data for associations that are frequent and have good confidence/lift values given a list of fuzzy variables for each antecedent. Computes a different ruleBase for each 
    class and then uses them to form a MasterRuleBase.

    Args:
        x: the data to mine. Dims: samples x features.
        fuzzy_variables: list of the fuzzy variables for each of the input variables.
        support_threshold: minimum threshold to decide if prune or not the rule.
        max_depth: maximum number of antecedents per rule.
        confidence_threshold: minimum confidence value.
        lift_threshold:

    Returns:
        a rulebase object with the rules denoted as good.
    """
    unique_classes, y_index = np.unique(y, return_inverse=True)
    rulebases, class_supports = [], []
    # The support of a rule on its class that the mining computes is the one the pruning needs for Type-1 sets only:
    # the other types reduce the interval or alpha-cut axes in another order there.
    type_1 = fuzzy_variables[0].fs_type == fs.FUZZY_SETS.t1
    # The memberships are evaluated once on all the rows and sliced per class (they are elementwise), when the
    # variables are the columns: otherwise each class evaluates them as it always did.
    x_values = _as_array(x)
    all_memberships = None
    if len(fuzzy_variables) == x_values.shape[1]:
        all_memberships = [np.asarray(fuzzy_variable(x_values[:, zx])) for zx, fuzzy_variable in enumerate(fuzzy_variables)]
        if any(m.ndim < 2 for m in all_memberships):
            all_memberships = None
    for yclass in unique_classes:
        selected_samples = np.equal(yclass, y)
        selected_x = x_values[selected_samples]
        class_memberships = None if all_memberships is None else [m[:, selected_samples] for m in all_memberships]

        rulebase, supports = _mine_class_rulebase(selected_x, fuzzy_variables, support_threshold, max_depth,
                                                  class_memberships)
        rulebases.append(rulebase)
        class_supports.append(supports if type_1 else None)

    master_rulebase = rl.MasterRuleBase(rulebases, list(map(str, unique_classes)))
    # The pruning compares the labels with the rule base indexes, so it gets
    # the labels encoded in the same order the rule bases were built.
    _prune_rules(x, y_index, master_rulebase, fuzzy_variables, confidence_threshold, lift_threshold, class_supports,
                 all_memberships)
    return master_rulebase


def simple_multiclass_mine_rulebase(x: pd.DataFrame, y: np.array, fuzzy_type:fs.FUZZY_SETS, support_threshold:float=0.05, max_depth:int=3,
                                    confidence_threshold:float=0.5, lift_threshold:float=1.1) -> rl.MasterRuleBase:
    """
    Search the data for associations that are frequent and have good confidence/lift values given a list of fuzzy variables for each antecedent. 
    Computes a different ruleBase for each class and then uses them to form a MasterRuleBase.

    Computes the fuzzy variables using a 3 label partition (low, medium, high).

    Args:
        x: the data to mine. Dims: samples x features.
        fuzzy_type: fuzzy type to use.
        support_threshold: minimum threshold to decide if prune or not the rule.
        max_depth: maximum number of antecedents per rule.

    Returns:
        a rulebase object with the rules denoted as good.
    """
    precomputed_partitions = utils.construct_partitions(x, fuzzy_type)
    return multiclass_mine_rulebase(x, y, precomputed_partitions, support_threshold, max_depth, 
                                    confidence_threshold=confidence_threshold, lift_threshold=lift_threshold)






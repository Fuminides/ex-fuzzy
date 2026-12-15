"""
This file contains the classes to perform rule classification evaluation.
"""
from functools import wraps

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from . import rules
from . import fuzzy_sets as fs
from . import permutation_test as pt
from . import bootstrapping_test as bt


def _shared_firing(method):
    """
    Runs an evaluation method inside the rule base's firing cache scope.

    The support, confidence, dominance and accuracy computations all ask the
    rule base for the same firing strengths. Within the scope the rule base
    computes them once and returns the same array to every request, so the
    values are exactly those of the repeated computations.
    """
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        scope = getattr(self.mrule_base, '_firing_cache_scope', None)
        if scope is None:
            return method(self, *args, **kwargs)
        with scope():
            return method(self, *args, **kwargs)
    return wrapped


# Below this many rules the rule-by-rule computation is the faster one: the grouped route's set-up (a transposed
# copy of the firing, the class masks) is not repaid. Both give the same bits.
_GROUPED_MIN_RULES = 8


def _consequent_runs(consequents: list) -> list:
    """The ``(start, stop)`` bounds of each maximal run of rules with the same consequent, in order."""
    bounds, start = [], 0
    for index in range(1, len(consequents)):
        if consequents[index] != consequents[index - 1]:
            bounds.append((start, index))
            start = index
    bounds.append((start, len(consequents)))
    return bounds


class _ClassMatches:
    """
    The samples of each class, for one evaluation: ``np.equal(y, consequent)`` as the evaluation of a single rule makes
    it, built the first time a rule of that consequent asks and kept for the others (a class without rules never
    reads ``y``).

    ``mask`` is None when that is not one flag per sample (labels given as a column, say): the per-rule route, which
    does whatever it always did with such labels, then takes over.
    """

    def __init__(self, y, n_samples: int) -> None:
        self.y = y
        self.n_samples = n_samples
        self.masks = {}
        self.weights_of = {}
        self.indexes_of = {}

    def mask(self, consequent):
        if consequent not in self.masks:
            mask = np.equal(self.y, consequent)
            regular = mask.dtype == bool and mask.shape == (self.n_samples,)
            self.masks[consequent] = mask if regular else None
        return self.masks[consequent]

    def weights(self, consequent) -> np.ndarray:
        """The 0/1 integers the support multiplies the firing by (an integer array keeps the dtype of the product)."""
        if consequent not in self.weights_of:
            self.weights_of[consequent] = np.array(self.mask(consequent), dtype=int)
        return self.weights_of[consequent]

    def indexes(self, consequent) -> np.ndarray:
        if consequent not in self.indexes_of:
            self.indexes_of[consequent] = np.flatnonzero(self.mask(consequent))
        return self.indexes_of[consequent]


class evalRuleBase():
    """
    Class to evaluate a set of rules given a evaluation dataset.
    """

    def __init__(self, mrule_base: rules.MasterRuleBase, X: np.array, y: np.array, precomputed_truth=None) -> None:
        """
        Creates the object with the rulebase to evaluate and the data to use in the evaluation.

        Args:
            mrule_base: The rule base to evaluate.
            X: array shape samples x features. The data to evaluate the rule base.
            y: array shape samples x 1. The labels of the data.

        Returns:
            None
        """
        self.mrule_base = mrule_base
        self.X = X
        self.y = y

        self.precomputed_truth = precomputed_truth

        if isinstance(np.array(y)[0], str):
            consequents_names = self.mrule_base.get_consequents_names()
            self.y = np.array([list(consequents_names).index(str(y)) for y in y])




    def compute_antecedent_pattern_support(self, X: np.array=None) -> np.array:
        """
        Computes the pattern support for each of the rules for the given X.
        Each pattern support firing strength is the result of the tnorm for all the antecedent memeberships,
        dvided by their number.

        Returns:
            array of shape rules x 2
        """
        data_X = X if X is not None else self.X
        precomputed_truth = self.precomputed_truth if self.precomputed_truth is not None else None

        antecedent_memberships = self.mrule_base.compute_firing_strengths(
            data_X, precomputed_truth=precomputed_truth)


        patterns = self._get_all_rules()

        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t1:
            res = np.zeros((len(patterns), ))
        elif self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2:
            res = np.zeros((len(patterns), 2))
        else:
            res = np.zeros((len(patterns), 2))

        for ix, pattern in enumerate(patterns):
            pattern_firing_strength = antecedent_memberships[:, ix]
            res[ix] = np.mean(pattern_firing_strength, axis=0)

        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2 or self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.gt2:
            res = np.mean(res, axis=1)

        return res

    def compute_pattern_support(self, X: np.array=None, y: np.array=None) -> np.array:

        """
        Computes the pattern support for each of the rules for the given X.
        Each pattern support firing strength is the result of the tnorm for all the antecedent memeberships,
        dvided by their number.

        Returns:
            array of shape rules x 2
        """
        data_X = X if X is not None else self.X
        data_y = y if y is not None else self.y
        precomputed_truth = self.precomputed_truth if self.precomputed_truth is not None else None

        antecedent_memberships = self.mrule_base.compute_firing_strengths(
            data_X, precomputed_truth=precomputed_truth)

        return self._support_from_firing(antecedent_memberships, data_y)


    def _support_from_firing(self, antecedent_memberships: np.array, data_y: np.array) -> np.array:
        """
        The pattern support of every rule, given the firing strengths of the samples and their labels.

        The rules of a consequent are reduced together. Every reduced axis is a contiguous row of a rules x samples
        table, so NumPy sums it as it summed the strided column of one rule (the same pairwise bracketing); the
        products are the same elementwise products, and the mean divides the same sum by the same count.
        """
        patterns = self._get_all_rules()

        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t1:
            res = np.zeros((len(patterns), ))
        elif self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2:
            res = np.zeros((len(patterns), 2))
        else:
            res = np.zeros((len(patterns), 2))

        consequents = self.mrule_base.get_consequents()
        interval = self.mrule_base.fuzzy_type() in (fs.FUZZY_SETS.t2, fs.FUZZY_SETS.gt2)
        n_rules = len(patterns)
        matches = _ClassMatches(data_y, antecedent_memberships.shape[0])
        if n_rules >= _GROUPED_MIN_RULES and all(matches.mask(consequent) is not None for consequent in set(consequents[:n_rules])):
            if interval:
                # The two bounds of a rule are separate rows: ``firing[:, ix, 0]`` is strided, its row is not.
                bounds = [np.ascontiguousarray(antecedent_memberships[:, :n_rules, side].T) for side in (0, 1)]
            else:
                table = np.ascontiguousarray(antecedent_memberships[:, :n_rules].T)
            for start, stop in _consequent_runs(consequents[:n_rules]):
                weights = matches.weights(consequents[start])
                if interval:
                    for side in (0, 1):
                        res[start:stop, side] = np.mean(bounds[side][start:stop] * weights, axis=1)
                else:
                    res[start:stop] = np.mean(table[start:stop] * weights, axis=1)
        else:
            res = self._support_per_rule(antecedent_memberships, data_y, res)

        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2 or self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.gt2:
            res = np.mean(res, axis=1)

        return res


    def _support_per_rule(self, antecedent_memberships: np.array, data_y: np.array, res: np.array) -> np.array:
        """The support of each rule on its own: what labels that are not a flat vector (the grouped route) get."""
        consequents = self.mrule_base.get_consequents()
        fuzzy_type = self.mrule_base.fuzzy_type()
        for ix, pattern in enumerate(self._get_all_rules()):
            consequent_match = np.array(np.equal(data_y, consequents[ix]), dtype=int)
            pattern_firing_strength = antecedent_memberships[:, ix]

            if fuzzy_type == fs.FUZZY_SETS.t2 or fuzzy_type == fs.FUZZY_SETS.gt2:
                res[ix, 0] = np.mean(pattern_firing_strength[:, 0] * consequent_match)
                res[ix, 1] = np.mean(pattern_firing_strength[:, 1] * consequent_match)
            else:
                res[ix] = np.mean(pattern_firing_strength.reshape(-1, ) * consequent_match.reshape(-1, ))

        return res


    def compute_aux_pattern_support(self) -> np.array:

        """
        Computes the pattern support for each of the rules for each of the classes for the given X.
        Each pattern support firing strength is the result of the tnorm for all the antecedent memeberships,
        dvided by their number.

        Returns:
            array of shape rules x 2
        """
        antecedent_memberships = self.mrule_base.compute_firing_strengths(
            self.X)

        patterns = self._get_all_rules()
        n_classes = len(np.unique(self.y))

        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t1:
            res = np.zeros((len(patterns), n_classes, ))
        elif self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2:
            res = np.zeros((len(patterns), n_classes, 2))
        else:
            res = np.zeros((len(patterns), n_classes, 2))

        for con_ix in range(n_classes):
            for ix, pattern in enumerate(patterns):
                consequent_match = np.equal(self.y, con_ix)
                pattern_firing_strength = antecedent_memberships[:, ix]
                consequent_match = consequent_match.reshape((-1,) + (1,) * (pattern_firing_strength.ndim - 1))

                res[ix, con_ix] = np.mean(pattern_firing_strength * consequent_match, axis=0)


        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2 or self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.gt2:
            res = np.mean(res, axis=2)

        return res



    def _get_all_rules(self) -> list[rules.RuleSimple]:
        """
        Returns a list of all the rules in the master rule base.

        Returns:
            list of rules.
        """
        res = []
        for jx in self.mrule_base.get_rules():
                res.append(jx)

        return res


    def compute_pattern_confidence(self, X: np.array=None, y: np.array=None, precomputed_truth=None) -> np.array:
        """
        Computes the pattern confidence for each of the rules for the given X.
        Each pattern confidence is the normalized firing strength.

        Returns:
            array of shape 1 x rules
        """
        data_X = X if X is not None else self.X
        data_y = y if y is not None else self.y
        precomputed_truth = self.precomputed_truth if self.precomputed_truth is not None else None

        antecedent_memberships = self.mrule_base.compute_firing_strengths(
            data_X, precomputed_truth=precomputed_truth)

        return self._confidence_from_firing(antecedent_memberships, data_y)


    def _confidence_from_firing(self, antecedent_memberships: np.array, data_y: np.array) -> np.array:
        """
        The pattern confidence of every rule, given the firing strengths of the samples and their labels.

        Grouped by consequent as :meth:`_support_from_firing` is, with the same layout rule: each sum runs over a
        contiguous row. The Type-2 denominator of a rule is one sum over its strided ``(samples, 2)`` view, which
        no other layout reproduces, so it stays a call per rule.
        """
        patterns = self._get_all_rules()

        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t1:
            res = np.zeros((len(patterns), ))
        elif self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2:
            res = np.zeros((len(patterns), 2))
        else:
            res = np.zeros((len(patterns), 2))
        consequents = self.mrule_base.get_consequents()
        interval = self.mrule_base.fuzzy_type() in (fs.FUZZY_SETS.t2, fs.FUZZY_SETS.gt2)
        n_rules = len(patterns)
        matches = _ClassMatches(data_y, antecedent_memberships.shape[0])
        if n_rules >= _GROUPED_MIN_RULES and all(matches.mask(consequent) is not None for consequent in set(consequents[:n_rules])):
            if interval:
                # The sums keep the dtype of the strengths, as the per-rule sums do: the quotient is formed in it.
                denominators = np.array([np.sum(antecedent_memberships[:, ix]) for ix in range(n_rules)])
            else:
                table = np.ascontiguousarray(antecedent_memberships[:, :n_rules].T)
                denominators = np.sum(table, axis=1)
            for start, stop in _consequent_runs(consequents[:n_rules]):
                indexes = matches.indexes(consequents[start])
                if interval:
                    # Only the class's samples and this run's rules are copied; each rule's row is its (m, 2) block.
                    selected = np.ascontiguousarray(np.moveaxis(
                        antecedent_memberships[:, start:stop][indexes], 1, 0))
                    numerators = np.sum(selected.reshape(stop - start, -1), axis=1)
                else:
                    numerators = np.sum(np.take(table[start:stop], indexes, axis=1), axis=1)
                divisors = denominators[start:stop]
                # A rule that fires on nothing has confidence 0.
                quotients = np.divide(numerators, divisors, out=np.zeros(stop - start), where=divisors != 0)
                res[start:stop] = quotients[:, None] if interval else quotients
        else:
            res = self._confidence_per_rule(antecedent_memberships, data_y, res)

        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2 or self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.gt2:
            res = np.mean(res, axis=1)

        return res


    def _confidence_per_rule(self, antecedent_memberships: np.array, data_y: np.array, res: np.array) -> np.array:
        """The confidence of each rule on its own: what labels that are not a flat vector get."""
        consequents = self.mrule_base.get_consequents()
        for ix, pattern in enumerate(self._get_all_rules()):
            antecedent_consequent_match = np.equal(data_y, consequents[ix])
            pattern_firing_strength = antecedent_memberships[:, ix]
            dem = np.sum(pattern_firing_strength)
            if dem == 0:
                res[ix] = 0
            else:
                res[ix] = np.sum(
                    pattern_firing_strength[antecedent_consequent_match]) / dem

        return res



    def compute_aux_pattern_confidence(self) -> np.array:

        """
        Computes the pattern confidence for each of the rules for the given X.
        Each pattern confidence is the normalized firing strength.

        Returns:
            array of shape rules x classes
        """
        antecedent_memberships = self.mrule_base.compute_firing_strengths(
            self.X)

        patterns = self._get_all_rules()
        n_classes = len(np.unique(self.y))
        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t1:
            res = np.zeros((len(patterns), n_classes, ))
        elif self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2:
            res = np.zeros((len(patterns), n_classes, 2))
        else:
            res = np.zeros((len(patterns), n_classes, 2))

        for consequent in range(n_classes):
            for ix, pattern in enumerate(patterns):
                antecedent_consequent_match = self.y == consequent
                pattern_firing_strength = antecedent_memberships[:, ix]
                dem = np.sum(pattern_firing_strength, axis=0)
                matched = np.sum(pattern_firing_strength[antecedent_consequent_match], axis=0)
                res[ix, consequent] = np.divide(matched, dem, out=np.zeros_like(dem, dtype=float), where=dem != 0)

        if self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.t2 or self.mrule_base.fuzzy_type() == fs.FUZZY_SETS.gt2:
            res = np.mean(res, axis=2)

        return res



    @_shared_firing
    def dominance_scores(self) -> np.array:
        """
        Returns the dominance score of each pattern for each rule.

        Returns:
            array of shape rules x 2
        """
        return self.compute_pattern_confidence() * self.compute_pattern_support()


    @_shared_firing
    def association_degree(self) -> np.array:
        """
        Returns the association degree of each rule for each sample.

        Returns:
            vector of shape rules
        """
        firing_strengths = self.mrule_base.compute_firing_strengths(self.X)
        dominance_scores = self.dominance_scores()
        if firing_strengths.ndim == 3:
            dominance_scores = dominance_scores[:, None]
        res = dominance_scores * firing_strengths

        if (self.mrule_base[0].fuzzy_type() == fs.FUZZY_SETS.t2) or (self.mrule_base[0].fuzzy_type() == fs.FUZZY_SETS.gt2):
            res = np.mean(res, axis=2)

        return res


    @_shared_firing
    def aux_dominance_scores(self) -> np.array:
        """
        Returns the dominance score of each pattern for each rule.

        Returns:
            array of shape rules x 2
        """
        return self.compute_aux_pattern_confidence() * self.compute_aux_pattern_support()


    @_shared_firing
    def add_rule_weights(self) -> None:
        """
        Add dominance score field to each of the rules present in the master Rule Base.
        """
        rules = self.mrule_base.get_rules()
        if len(rules) == 0:
            return

        supports = self.compute_pattern_support()
        confidences = self.compute_pattern_confidence()
        # The score of ``dominance_scores``: the same product of the same two arrays, in the same order.
        scores = confidences * supports

        aux_counter = 0
        for jx in range(len(rules)):
                rules[jx].score = scores[aux_counter]
                rules[jx].support = supports[aux_counter]
                rules[jx].confidence = confidences[aux_counter]
                
                aux_counter += 1
    

    @_shared_firing
    def add_auxiliary_rule_weights(self) -> None:
        """
        Add dominance score field to each of the rules present in the master Rule Base for each consequent.
        They are labeled as aux_score, aux_support and aux_confidence. (Because they are not the main rule weights)
        """
        supports = self.compute_aux_pattern_support()
        confidences = self.compute_aux_pattern_confidence()
        scores = self.aux_dominance_scores()

        aux_counter = 0
        rules = self.mrule_base.get_rules()
        for jx in range(len(rules)):
                rules[jx].aux_score = scores[aux_counter]
                rules[jx].aux_support = supports[aux_counter]
                rules[jx].aux_confidence = confidences[aux_counter]
                
                aux_counter += 1


    def _winners(self, X: np.array) -> tuple:
        """The winning rule of each sample of ``X`` (-1: none) and the consequent each one predicts."""
        winning_rules, _winning_association_degrees = self.mrule_base._winning_rules(
            X, precomputed_truth=self.precomputed_truth)
        return winning_rules, self.mrule_base._winning_consequents(winning_rules, False)


    @_shared_firing
    def add_classification_metrics(self, X: np.array=None, y: np.array=None, winners: tuple=None) -> None:
        """
        Adds the accuracy of each rule in the master rule base. It also adds the f1, precision and recall scores.
        If X and y are None uses the train set.

        Args:
            X: array of shape samples x features
            y: array of shape samples
            winners: the result of ``_winners`` for these samples, when the caller has it already (the rule
                weights must not have changed since).
        """
        # Early return if no rules exist
        if len(self.mrule_base.get_rules()) == 0:
            return

        if X is not None:
            actual_X = X
            actual_y = y
        else:
            actual_X = self.X
            actual_y = self.y

        if isinstance(actual_y, list):
            actual_y = np.array(actual_y)

        if not hasattr(self.mrule_base.get_rules()[0], 'score'):
            self.add_rule_weights()


        winning_rules, preds = self._winners(actual_X) if winners is None else winners


        # Predictions are consequent indexes, so they are named when the labels are names.
        consequents_names = self.mrule_base.get_consequents_names()
        if isinstance(actual_y[0], str):
            preds = np.array([str(consequents_names[int(p)]) if p != -1 else 'Unknown' for p in preds])

        # A rule's accuracy is the share of the samples it wins that its consequent classifies as the label says: two
        # integer counts and one division, as ``accuracy_score`` makes it. A sample no rule wins (-1) counts for none.
        actual_y = np.asarray(actual_y)
        if actual_y.ndim == 2 and actual_y.shape[1] == 1:
            actual_y = actual_y[:, 0]
        rules = self.mrule_base.get_rules()
        won = winning_rules >= 0
        wins = np.bincount(winning_rules[won], minlength=len(rules))
        hits = np.bincount(winning_rules[won & (actual_y == preds)], minlength=len(rules))
        for jx in range(len(rules)):
                rules[jx].accuracy = float(hits[jx] / wins[jx]) if wins[jx] > 0 else 0.0
                
    
    @_shared_firing
    def classification_eval(self, weights_done: bool = False, winners: tuple = None) -> float:
        """
        Returns the matthews correlation coefficient for a classification task using
        the rules evaluated.

        Args:
            weights_done: True when the caller has just computed the rule weights (``add_rule_weights``) and no
                rule has changed since, so they are not computed again. The default computes them first.
            winners: the result of ``_winners`` for the evaluator's samples, when the caller has it already (with
                the same rule weights).

        Returns:
            mattews correlation coefficient. (float in [-1, 1])
        """
        # Handle empty rule base
        if len(self.mrule_base.get_rules()) == 0:
            self.mcc = 0.0
            self.acc = 0.0
            return self.mcc

        from sklearn.metrics import matthews_corrcoef
        if not weights_done:
            self.add_rule_weights()
        preds = (self._winners(self.X) if winners is None else winners)[1]

        self.mcc = matthews_corrcoef(self.y, preds)
        self.acc = accuracy_score(self.y, preds)

        return self.mcc


    def size_antecedents_eval(self, tolerance=0.1) -> float:
        """
        Returns the share of the possible conditions the rule base leaves unused.

        Over the rules whose dominance score exceeds the tolerance, it is 1 - conditions / (rules x input variables),
        so shorter rules score higher. It is 0 when a class has no rules.

        Args:
            tolerance: float in [0, 1]. The tolerance for the dominance score. Default 0.1

        Returns:
            float in [0, 1] with the score.
        """
        possible_rule_size = 0
        effective_rule_size = 0

        for rule_base in self.mrule_base.get_rulebases():
            if len(rule_base) > 0:
                for rule in rule_base:
                    rscore = np.mean(rule.score)
                    if rscore > tolerance:
                        possible_rule_size += len(rule.antecedents)
                        # No antecedents for this rule
                        if sum(np.array(rule.antecedents) != -1) == 0:
                            effective_rule_size += len(rule.antecedents)
                        else:
                            effective_rule_size += sum(
                                np.array(rule.antecedents) != -1)

            else:
                return 0.0  # If one consequent does not have rules, then we return 0.0

        try:
            rule_density = 1 - effective_rule_size / possible_rule_size  # Antecedents used
        except ZeroDivisionError:
            rule_density = 0.0

        return rule_density
    

    def effective_rulesize_eval(self, tolerance=0.1) -> float:
        """
        Returns the share of rules that are effective.

        A rule is effective when its dominance score exceeds the tolerance and it has at least one condition.
        It is 0 when a class has no rules. It does not depend on how many rules there are.

        Args:
            tolerance: float in [0, 1]. The tolerance for the dominance score. Default 0.1

        Returns:
            float in [0, 1] with the score.
        """
        possible_rules = len(self.mrule_base.get_rules())
        effective_rules = 0

        for rule_base in self.mrule_base.get_rulebases():
            if len(rule_base) > 0:
                for rule in rule_base:
                    rscore = np.mean(rule.score)
                    if rscore > tolerance:
                        # No antecedents for this rule
                        if not np.all(np.equal(np.array(rule.antecedents), -1)):
                            effective_rules += 1
                        
            else:
                return 0.0  # If one consequent does not have rules, then we return 0.0

        # Every consequent has at least one rule at this point.
        return effective_rules / possible_rules


    def p_permutation_classifier_validation(self, n=100, r=10, X: np.array = None, y: np.array = None,
                                            random_state=None) -> float:
        """
        Permutation tests of the rule base and of each rule (see ``ex_fuzzy.permutation_test``).
        Returns the p-value for the label permutation test and the feature coalition test.

        The rules are kept fixed, so the p-values are valid only on data the rule base was not fitted on. The
        evaluator's own samples are used by default; when those are the training samples, the values are naive.

        Args:
            n: int. Number of permutations.
            r: int. Number of repetitions to estimate the original error rate.
            X: evaluation samples; the evaluator's samples by default.
            y: their labels (consequent indexes); the evaluator's labels by default.
            random_state: seed of the permutations.

        Returns:
            p-value of the permutation test.
        """
        X = self.X if X is None else X
        y = self.y if y is None else y
        rng = np.random.default_rng(random_state)
        test1 = pt.permutation_labels_test(self.mrule_base, X, y, k=n, r=r, random_state=rng)
        test2 = pt.permute_columns_class_test(self.mrule_base, X, y, k=n, r=r, random_state=rng)

        pt.rulewise_label_permutation_test(self.mrule_base, X, y, k=n, r=r, random_state=rng)
        pt.rulewise_column_permutation_test(self.mrule_base, X, y, k=n, r=r, random_state=rng)

        self.mrule_base.p_value_class_structure = test1
        self.mrule_base.p_value_feature_coalition = test2

        return test1, test2
    

    def p_bootstrapping_rules_validation(self, n=100, X: np.array = None, y: np.array = None) -> float:
        """
        Bootstrap p-value of every rule against random rules, and bootstrap intervals of its confidence and
        support, on the evaluator's samples or on the given ones (valid only on data the rules were not chosen
        on; see :meth:`p_permutation_classifier_validation`).
        """
        X = self.X if X is None else X
        y = self.y if y is None else y
        rules_p_values =  bt.compute_rule_p_value(self.mrule_base, X, y, n).flatten()

        for jx, rule in enumerate(self.mrule_base.get_rules()):
            rule.boot_p_value = rules_p_values[jx]

        confidence_interval = self.bootstrap_confidence_confinterval(X, y, n)
        support_interval = self.bootstrap_support_confinterval(X, y, n)

        for jx, rule in enumerate(self.mrule_base.get_rules()):
            rule.boot_confidence_interval = confidence_interval[:, jx]
            rule.boot_support_interval = support_interval[:, jx]



    @_shared_firing
    def add_full_evaluation(self, weights_done: bool = False):

        """
        Adds classification scores, both Dominance Scores and accuracy metrics, for each individual rule.

        Args:
            weights_done: True when every rule already carries the support, confidence and score of this
                evaluator's samples (for example the survivors of a pruning that followed ``add_rule_weights``),
                so they are not computed again. The default computes them.
        """
        if not weights_done:
            self.add_rule_weights()
        # The winners are the same for the per-rule accuracies and for the global metrics: found once.
        winners = self._winners(self.X) if self.mrule_base.get_rules() else None
        self.add_classification_metrics(winners=winners)
        # The weights are in place in either case: classification_eval does not compute them a second time.
        self.classification_eval(weights_done=True, winners=winners)
    

    def bootstrap_support_rules(self, X: np.array, y: np.array, n_samples: int):
        """
        Bootstraps the support of the rules in the classifier.
        """
        supports = np.zeros((n_samples, len(self.mrule_base.get_rules())))

        if self.precomputed_truth is not None:
            # The firing then comes from the stored memberships whatever rows are resampled: keep the draw-by-draw path.
            samples = bt.generate_bootstrap_samples(X, y, n_samples)
            for i, sample in enumerate(samples):
                supports[i] = self.compute_pattern_support(sample[0], sample[1])
            return supports

        # A sample's firing does not depend on the other samples, so a resample's firing is the rows of the firing of
        # X: the rows are the same numbers, and the per-rule reductions run on them as before.
        firing = self.mrule_base.compute_firing_strengths(X)
        for i, idx in enumerate(bt.bootstrap_indices(X.shape[0], n_samples)):
            supports[i] = self._support_from_firing(firing[idx], y[idx])

        return supports


    def bootstrap_confidence_rules(self, X: np.array, y: np.array, n_samples: int):
        """
        Bootstraps the confidence of the rules in the classifier.
        """
        y = np.array(y)
        confidences = np.zeros((n_samples, len(self.mrule_base.get_rules())))

        if self.precomputed_truth is not None:
            # See bootstrap_support_rules.
            samples = bt.generate_bootstrap_samples(X, y, n_samples)
            for i, sample in enumerate(samples):
                confidences[i] = self.compute_pattern_confidence(sample[0], sample[1])
            return confidences

        firing = self.mrule_base.compute_firing_strengths(X)
        for i, idx in enumerate(bt.bootstrap_indices(X.shape[0], n_samples)):
            confidences[i] = self._confidence_from_firing(firing[idx], y[idx])

        return confidences


    def bootstrap_support_confinterval(self, X: np.array, y: np.array, n_samples: int):
        """
        Bootstraps the support of the rules in the classifier.
        """
        supports = self.bootstrap_support_rules(X, np.array(y), n_samples)
        conf_interval = np.percentile(supports, [2.5, 97.5], axis=0)
        return conf_interval



    def bootstrap_confidence_confinterval(self, X: np.array, y: np.array, n_samples: int):
        """
        Bootstraps the confidence of the rules in the classifier.
        """
        confidences = self.bootstrap_confidence_rules(X, np.array(y), n_samples)
        conf_interval = np.percentile(confidences, [2.5, 97.5], axis=0)
        return conf_interval

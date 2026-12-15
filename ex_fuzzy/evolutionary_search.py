"""
Evolutionary Search for Fuzzy Rule Selection

This module provides optimization classes for selecting optimal subsets of fuzzy rules
from a candidate pool using evolutionary algorithms. It's designed for scenarios where
you have a pre-generated set of candidate rules and want to find the best combination
for your classification problem.

Main Components:
    - ExploreRuleBases: Genetic algorithm-based rule selection from candidate pools
    - Fitness evaluation for rule subset quality
    - Integration with pymoo optimization framework

Use Cases:
    - Rule subset selection from large candidate pools
    - Ensemble creation from pre-computed rules
    - Feature selection at the rule level
    - Optimizing rule combinations for specific datasets
"""

import numpy as np
import pandas as pd
from typing import Optional, Any

# Import necessary modules
from ._problem import Integer, Problem
from . import _array_fitness as arrfit
from ._fitness import (DEFAULT_COMPACTNESS_WEIGHT, DEFAULT_COVERAGE_WEIGHT, _class_priors, _ClassRows,
                       _LabelDomain, score_rulebase, score_rulebase_objects)
from . import fuzzy_sets as fs
from . import rules


#: Bytes of the firing table of the whole candidate pool above which ``ExploreRuleBases`` scores each candidate by
#: building its rule base (the table is ``samples x pool x 8`` bytes, twice that for interval Type-2).
POOL_TABLE_BYTES = 128 * 2 ** 20


class _PoolScorer:
    """
    The firing strengths of every rule of a candidate pool, computed once, and the objective of any selection of
    its rules from them.

    A rule's firing strength depends only on the rule and on the memberships of the samples, so the columns of a
    selection are those the candidate's own rule base fires, bit for bit; they are copied contiguous, in the
    candidate's rule order (class-major, in the order of the gene), and scored by the array scorers, which mirror
    ``_fitness.score_rulebase`` step by step. The table and the constants are read-only after construction,
    so threads may share the scorer; scoring writes the scores on the rules of the pool, as the rule base route does
    (see :meth:`_leave_scores`).
    """

    def __init__(self, problem: 'ExploreRuleBases', pool: rules.MasterRuleBase, firing: np.ndarray,
                 pool_rules: list) -> None:
        self.X, self.y, self.truth = problem.X, problem.y, problem._precomputed_truth
        self.rules = pool_rules
        self.n_classes = len(pool)
        self.interval = firing.ndim == 3
        # Type-1 candidates run on a rule-major table; the interval Type-2 scorer reads samples x rules x 2.
        self.table = firing if self.interval else np.ascontiguousarray(firing.T)
        self.consequents = np.fromiter((index for index, rule_base in enumerate(pool) for _ in range(len(rule_base))),
                                       dtype=int, count=len(pool_rules))
        self.conditions = np.fromiter((rules.rule_length(rule) for rule in pool_rules), dtype=int,
                                      count=len(pool_rules))
        y = np.asarray(problem.y)
        self.labels = _LabelDomain.build(y, self.n_classes)
        self.class_rows = _ClassRows(y)
        for consequent in range(self.n_classes):
            self.class_rows.mask(consequent)
            self.class_rows.index(consequent)

    @classmethod
    def build(cls, problem: 'ExploreRuleBases') -> Optional['_PoolScorer']:
        """The scorer of the problem's pool, or None where the candidates are scored through their rule bases."""
        if (problem.fuzzy_type not in (fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2)
                or np.asarray(problem.y).dtype.kind not in 'biuf'):
            return None
        pool_rules = problem.candidate_rules.get_rules()
        n_samples, n_pool = len(problem.X), len(pool_rules)
        tail = 2 if problem.fuzzy_type == fs.FUZZY_SETS.t2 else 1
        if not n_pool or not n_samples or n_samples * n_pool * 8 * tail > POOL_TABLE_BYTES:
            return None
        # Rules with modifiers, or of another format than the plain ones, are fired in ways their rule bases choose
        # among, and rules that a candidate's own rule base would merge are not columns of a table.
        if any(type(rule) is not rules.RuleSimple or rule.modifiers is not None for rule in pool_rules):
            return None
        pool = problem._construct_ruleBase(np.arange(n_pool), problem.fuzzy_type)
        if [id(rule) for rule in pool.get_rules()] != [id(rule) for rule in pool_rules]:
            return None
        firing = pool.compute_firing_strengths(problem.X, precomputed_truth=problem._precomputed_truth)
        if firing.shape[:2] != (n_samples, n_pool):
            return None
        return cls(problem, pool, firing, pool_rules)

    def score(self, problem: 'ExploreRuleBases', x: np.ndarray) -> Optional[Any]:
        """The objective of the selection ``x`` (rule indexes), or None when it is not one the table covers."""
        x = x.astype(int)
        n_pool = len(self.consequents)
        if x.size and (x.min() < 0 or x.max() >= n_pool):
            return None
        # The rules of the candidate: each once, at its first place in the gene, grouped by consequent.
        chosen = np.fromiter(dict.fromkeys(x.tolist()), dtype=int)
        if not len(chosen):
            return None
        chosen = chosen[np.argsort(self.consequents[chosen], kind='stable')]
        decoded = arrfit._DecodedCandidate(arrfit._ConditionCounts(self.conditions[chosen]),
                                           self.consequents[chosen], np.ones(len(chosen)))
        record = {}
        arguments = (self.y, self.n_classes, 0, False, problem.tolerance, problem.alpha_, problem.beta_)
        if self.interval:
            firing = np.ascontiguousarray(self.table[:, chosen])
            score = arrfit.score_firing(decoded, firing, *arguments, True, self.labels,
                                        max_conditions=problem._max_conditions, pareto=problem.pareto,
                                        record=record)
        else:
            score = arrfit.score_candidate_rule_major(
                decoded, self.table[chosen], self.y, self.class_rows, self.n_classes, 0, False, problem.tolerance,
                problem.alpha_, problem.beta_, self.labels, max_conditions=problem._max_conditions,
                pareto=problem.pareto, record=record)
        self._leave_scores(chosen, record)
        return score

    def _leave_scores(self, chosen: np.ndarray, record: dict) -> None:
        """
        Leave on the rules of the pool what scoring the rule base of the candidate leaves on them: every rule its
        dominance score and its accuracy as winner, and then the rules that were kept the score of the second pass.
        The rules are the pool's own objects, which the rule bases of other candidates share, so the values are
        those of the last rule base scored, as they have always been, and the attributes are created in the same order.
        """
        scores, accuracy, wins = record['scores'], record['accuracy'], record['wins']
        selected = [self.rules[index] for index in chosen.tolist()]
        for position, rule in enumerate(selected):
            rule.score = scores[position]
            rule.accuracy = accuracy[position] if wins[position] else 0.0
        keep = record.get('keep')
        if keep is not None and keep.any():
            final = record.get('final', scores[keep])
            for rule, value in zip([rule for rule, kept in zip(selected, keep.tolist()) if kept], final):
                rule.score = value


class ExploreRuleBases(Problem):
    """
    Evolutionary search for optimal rule subset selection.
    
    This class formulates the rule selection problem as a pymoo optimization problem,
    where the goal is to find the best subset of rules from a candidate pool that
    maximizes classification performance while maintaining rule base simplicity.
    
    The genetic algorithm explores different combinations of candidate rules to build
    an optimal rule base for the given dataset.
    
    Attributes:
        X (np.array): Training data samples (n_samples, n_features)
        y (np.array): Training labels (n_samples,)
        nRules (int): Number of rules to select from candidates
        n_classes (int): Number of target classes
        candidate_rules (rules.MasterRuleBase): Pool of candidate rules
        tolerance (float): Tolerance for rule evaluation
        fuzzy_type (fs.FUZZY_SETS): Type of fuzzy sets used
    
    Example:
        >>> # Assuming you have candidate_rules already generated
        >>> problem = ExploreRuleBases(
        ...     X=X_train, y=y_train, nRules=20, 
        ...     n_classes=3, candidate_rules=candidate_pool
        ... )
        >>> # Use with pymoo optimizer
        >>> from pymoo.algorithms.soo.nonconvex.ga import GA
        >>> from pymoo.optimize import minimize
        >>> from ex_fuzzy.evolutionary_backends import as_pymoo_problem
        >>> algorithm = GA(pop_size=50)
        >>> res = minimize(as_pymoo_problem(problem), algorithm, ('n_gen', 100))
    """

    def __init__(self, X: np.array, y: np.array, nRules: int, n_classes: int,
                 candidate_rules: rules.MasterRuleBase, thread_runner: Optional[Any]=None,
                 tolerance:float = 0.01, alpha: float = DEFAULT_COMPACTNESS_WEIGHT,
                 beta: float = DEFAULT_COVERAGE_WEIGHT, pareto: bool = False) -> None:
        """
        Initialize the rule selection optimization problem.

        Args:
            X: np array or pandas dataframe samples x features.
            y: np vector containing the target classes. vector sample
            nRules: number of rules to select from the candidate pool
            n_classes: number of classes in the problem.
            candidate_rules: MasterRuleBase object containing candidate rules.
            thread_runner: Optional elementwise runner, such as ``StarmapParallelization``
            tolerance: float. Dominance score below which rules are pruned.
            alpha: float. Weight of the compactness penalty (see ``BaseFuzzyRulesClassifier.reparametrize_loss``).
            beta: float. Weight of the class-coverage penalty.
            pareto: if True, two objectives for a Pareto search, as in ``FitRuleBase``.
        """
        try:
            self.var_names = list(X.columns)
            self.X = X.values
        except AttributeError:
            self.X = X
            self.var_names = [str(ix) for ix in range(X.shape[1])]

        self.tolerance = tolerance
        self.alpha_ = alpha
        self.beta_ = beta
        self.pareto = pareto
        self.fuzzy_type = candidate_rules.fuzzy_type()
        self.y = y
        self.nCons = 1  # This is fixed to MISO rules.
        self.n_classes = n_classes
        # Every decoded rule base falls back to these when no rule fires, as the objective does.
        self._class_priors = _class_priors(np.asarray(y), n_classes)
        self.candidate_rules = candidate_rules
        self.nRules = nRules
        self._precomputed_truth = rules.compute_antecedents_memberships(
            candidate_rules.get_antecedents(), X
        )

        self.fuzzy_type = self.candidate_rules[0].antecedents[0].fuzzy_type()

        self.min_bounds = np.min(self.X, axis=0)
        self.max_bounds = np.max(self.X, axis=0)

        nTotalRules = len(self.candidate_rules.get_rules())
        longest = max((rules.rule_length(rule) for rule in self.candidate_rules.get_rules()), default=1)
        self._max_conditions = self.nRules * max(longest, 1)
        # Each gene position selects one rule from the candidate pool
        vars = {ix: Integer(bounds=[0, nTotalRules - 1]) for ix in range(self.nRules)}
        varbound = np.array([[0, nTotalRules- 1]] * self.nRules)

        nVar = len(vars.keys())
        if thread_runner is not None:
            super().__init__(
                vars=vars,
                n_var=nVar,
                n_obj=2 if pareto else 1,
                elementwise=True,
                vtype=int,
                xl=varbound[:, 0],
                xu=varbound[:, 1],
                elementwise_runner=thread_runner)
        else:
            super().__init__(
                vars=vars,
                n_var=nVar,
                n_obj=2 if pareto else 1,
                elementwise=True,
                vtype=int,
                xl=varbound[:, 0],
                xu=varbound[:, 1])
        # The firing strengths of the whole pool, once; a candidate is scored from the columns it selects.
        self._pool_scorer = _PoolScorer.build(self)


    def _construct_ruleBase(self, x: np.array, fuzzy_type: fs.FUZZY_SETS, 
                           ds_mode:int=0, allow_unknown:bool=False) -> rules.MasterRuleBase:
        """
        Construct a rule base from selected candidate rules.

        Args:
            x: Gene representing selected rule indices from the candidate pool
            fuzzy_type: FUZZY_SET enum type in fuzzy_sets module
            ds_mode: int. Mode for the dominance score. 0: normal dominance score,
                1: rules without weights, 2: weights optimized for each rule
            allow_unknown: if True, allows unknown class in classification

        Returns:
            MasterRuleBase object with selected rules
        """
        x = x.astype(int)
        # Each gene position names one rule of the candidate pool, in class-major order.
        total_rules = self.candidate_rules.get_rules()
        rule_consequents = sum([[ix] * len(rule_base) for ix, rule_base in enumerate(self.candidate_rules)], [])
        antecedents = self.candidate_rules[0].antecedents

        # One rule base per consequent, empty when no selected rule belongs to it, so
        # that every rule base stays aligned with its consequent.
        rule_bases = []
        for consequent in range(len(self.candidate_rules)):
            rule_list = [total_rules[val] for val in x if rule_consequents[val] == consequent]
            if fuzzy_type == fs.FUZZY_SETS.t1:
                rule_bases.append(rules.RuleBaseT1(antecedents, rule_list))
            elif fuzzy_type == fs.FUZZY_SETS.t2:
                rule_bases.append(rules.RuleBaseT2(antecedents, rule_list))
            else:
                rule_bases.append(rules.RuleBaseGT2(antecedents, rule_list))

        res = rules.MasterRuleBase(rule_bases, list(range(len(self.candidate_rules))),
                                   ds_mode=ds_mode, allow_unknown=allow_unknown)
        res.class_priors = self._class_priors
        return res


    def _evaluate(self, x: np.array, out: dict, *args, **kwargs):
        """
        Evaluate the fitness of a rule subset selection.

        Args:
            x: Gene representing selected rule indices
            out: dict where the F field is the fitness (to be minimized)
        """
        score = self._pool_score(x)
        if score is None:
            ruleBase = self._construct_ruleBase(x, self.fuzzy_type)
            score = self.fitness_func(
                ruleBase, self.X, self.y, self.tolerance, self.alpha_, self.beta_,
                precomputed_truth=self._precomputed_truth
            )
        if self.pareto:
            quality, compactness = score
            out["F"] = np.array([1 - quality, compactness])
        else:
            out["F"] = 1 - score
    
    
    def _pool_score(self, x: np.ndarray):
        """
        The objective of the selection ``x`` from the firing table of the pool, or None where the rule base of the
        selection is scored (a replaced objective or rule construction, data that is no longer the pool's, or a
        pool without a table).
        """
        scorer = getattr(self, '_pool_scorer', None)
        if (scorer is None or 'fitness_func' in self.__dict__ or '_construct_ruleBase' in self.__dict__
                or type(self).fitness_func is not ExploreRuleBases.fitness_func
                or type(self)._construct_ruleBase is not ExploreRuleBases._construct_ruleBase
                or self.X is not scorer.X or self.y is not scorer.y
                or self._precomputed_truth is not scorer.truth):
            return None
        return scorer.score(self, x)


    def fitness_func(self, ruleBase: rules.RuleBase, X:np.array, y:np.array, 
                    tolerance:float, alpha:float=0.0, beta:float=0.0, 
                    precomputed_truth=None) -> float:
        """
        Compute fitness for a rule base.

        The same objective as the main genetic search: the macro F1 of the
        pruned rule base minus the class-coverage and compactness penalties
        (see ``BaseFuzzyRulesClassifier.reparametrize_loss``).

        Args:
            ruleBase: RuleBase object to evaluate
            X: Training samples (n_samples, n_features)
            y: Training labels (n_samples,)
            tolerance: Dominance score below which rules are pruned
            alpha: Weight of the compactness penalty (default: 0.0)
            beta: Weight of the class-coverage penalty (default: 0.0)
            precomputed_truth: Precomputed membership values (optional)

        Returns:
            Fitness score (higher is better)
        """
        exact = (np.asarray(y).dtype.kind in 'biuf'
                 and self.fuzzy_type in (fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2))
        score = score_rulebase if exact else score_rulebase_objects
        return score(ruleBase, X, y, tolerance, alpha, beta, precomputed_truth,
                     max_conditions=self._max_conditions, pareto=self.pareto)

"""
Evolutionary Optimization for Fuzzy Rule Base Learning

This module implements genetic algorithm-based optimization for learning fuzzy rule bases.
It provides automatic rule discovery, parameter tuning, and structure optimization for
fuzzy inference systems using evolutionary computation techniques.

Main Components:
    - FitRuleBase: Core optimization problem class for genetic algorithms
    - Fitness functions: Multiple objective functions for rule quality assessment
    - Genetic operators: Specialized crossover, mutation, and selection for fuzzy rules
    - Multi-objective optimization: Support for macro F1 vs. complexity trade-offs
    - Parallel evaluation: Efficient fitness evaluation using multiple threads
    - Integration with Pymoo: Leverages the Pymoo optimization framework

The module supports automatic learning of:
    - Rule antecedents (which variables and linguistic terms to use)
    - Rule consequents (output class assignments)
    - Rule structure (number of rules, complexity constraints)
    - Membership function parameters (when combined with other modules)

Key Features:
    - Stratified cross-validation for robust fitness evaluation
    - Macro F1 fitness, robust to imbalanced classes
    - Support for Type-1, Type-2, and General Type-2 fuzzy systems
    - Automatic handling of imbalanced datasets
    - Configurable complexity penalties to avoid overfitting
"""
import contextlib
import copy
import os 
import time
import warnings
from functools import wraps
from typing import Callable, Any, Optional, Union

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.base import BaseEstimator, ClassifierMixin
from multiprocessing.pool import ThreadPool

# Import backend abstraction
# Optimizer-independent problem base: importing this module imports no pymoo.
from ._problem import Integer, Problem, StarmapParallelization
from . import evolutionary_backends as ev_backends
from . import _proba
from . import fuzzy_sets as fs
from . import rules
from . import eval_rules as evr
from . import rule_mixture
from . import vis_rules
from .evolutionary_search import ExploreRuleBases
from ._fitness import (DEFAULT_COMPACTNESS_WEIGHT, DEFAULT_COVERAGE_WEIGHT, _class_priors, remap_term,
                       term_gene)


class _ConstructorValue:
    """Marker for fit arguments that default to the classifier's constructor setting."""

    def __repr__(self) -> str:
        return 'CONSTRUCTOR'


#: Default of the search settings of ``fit``: use the value given to the constructor.
CONSTRUCTOR = _ConstructorValue()


def _resolve(value, default):
    return default if value is CONSTRUCTOR else value


def _check_no_missing(X, name: str = 'X') -> None:
    """
    Reject missing or infinite feature values, which have no membership degree.

    A NaN feature would give NaN firing strengths, and argmax would then pick the
    first rule silently. Impute the data first, or use FERL with an observed mask.
    """
    values = X.values if hasattr(X, 'values') else np.asarray(X)
    if values.dtype.kind in 'fc':
        invalid = ~np.isfinite(values)
    elif values.dtype.kind in 'biu':
        return
    else:
        invalid = np.asarray(pd.isna(values), dtype=bool)
    if np.any(invalid):
        columns = np.flatnonzero(np.any(np.atleast_2d(invalid), axis=0)).tolist()
        raise ValueError(f'{name} contains missing or infinite values in columns {columns}. Fuzzy rule '
                         'classifiers need complete feature values: impute them first, or use FERL with an '
                         'observed mask for missing features.')


def _fit_scoped_thread_runner(fit_method):
    """
    Create a classifier-owned PyMoo runner for one ``fit`` call only.

    A caller can manually assign ``thread_runner``; that runner is external and
    must never be closed here.  Constructor-configured workers, however, are
    owned by the classifier for precisely the duration of one fit.
    """
    @wraps(fit_method)
    def wrapped(self, *args, **kwargs):
        external_runner = self.thread_runner
        runner_count = getattr(self, 'runner', 1)
        owns_pool = (
            external_runner is None
            and isinstance(runner_count, (int, np.integer))
            and runner_count > 1
        )
        if not owns_pool:
            return fit_method(self, *args, **kwargs)

        pool = ThreadPool(runner_count)
        try:
            self.thread_runner = StarmapParallelization(pool.starmap)
            self.thread_runner._owned_by_fit = True
            return fit_method(self, *args, **kwargs)
        finally:
            # The wrapper owns a bound pool method.  Drop it and join workers
            # on all exits, including optimizer, callback, and finalization
            # exceptions.
            self.thread_runner = external_runner
            pool.close()
            pool.join()

    return wrapped


def _partition_genes(n_terms: int, fuzzy_type: fs.FUZZY_SETS) -> int:
    """Genes a variable with ``n_terms`` linguistic terms takes in a chromosome that optimizes the partitions:
    trapezoids sharing their borders, 4 per term but the last (3) for T1, 6 per term but the last (2) for T2."""
    if fuzzy_type == fs.FUZZY_SETS.t1:
        return (n_terms - 1) * 4 + 3
    return (n_terms - 1) * 6 + 2


def _class_beliefs(degrees: np.ndarray, consequents, n_classes: int) -> np.ndarray:
    """Belief in each class, the largest association degree of its rules: ``(n_samples, n_classes)``."""
    beliefs = np.zeros((degrees.shape[0], n_classes))
    for jx, consequent in enumerate(consequents):
        beliefs[:, consequent] = np.maximum(beliefs[:, consequent], degrees[:, jx])
    return beliefs


class BaseFuzzyRulesClassifier(ClassifierMixin, BaseEstimator):
    """
    Class that is used as a classifier for a fuzzy rule based system. Supports precomputed and optimization of the linguistic variables.
    """

    # Defaults of the mixture options for classifiers pickled before they existed.
    inference = 'winning_rule'
    mixture_C = 1.0
    mixture_non_negative = False
    mixture_search = False
    # Classifiers pickled before mixture_pruning existed searched with the winning-rule pruning.
    mixture_pruning = 'winning_rule'
    mixture_prune_threshold = rule_mixture.MIXTURE_PRUNE_THRESHOLD
    mixture_ = None
    # Classifiers pickled before ordinal conditions existed searched single terms only.
    ordinal_conditions = False
    compound_terms = None
    pareto_min_score_ratio = 0.8
    # Classifiers pickled before rule_format existed fit again with 'auto'.
    rule_format = 'auto'

    def __init__(self,  nRules: int = 30, nAnts: int = 4, fuzzy_type: fs.FUZZY_SETS = fs.FUZZY_SETS.t1, tolerance: float = 0.0, class_names: list[str] = None,
                 n_linguistic_variables: Union[list, int] = 3, verbose=False, linguistic_variables: list[fs.fuzzyVariable] = None, categorical_mask: list[int] = None,
                 domain: list[float] = None, n_class: int=None, precomputed_rules: rules.MasterRuleBase=None, runner: int=1, ds_mode: Union[int, str] = 0, allow_unknown:bool=False, backend: str='pymoo',
                 detect_categorical: bool = True, n_gen: int = 70, pop_size: int = 30, patience: Optional[int] = 10,
                 min_delta: float = 1e-4, random_state: int = 33, var_prob: float = 0.3, sbx_eta: float = 3.0,
                 mutation_eta: float = 7.0, tournament_size: int = 3, algorithm: str = 'ga',
                 batch_size: Optional[int] = None, initial_data_fraction: Optional[float] = None,
                 full_data_at: float = 0.5, inference: str = 'winning_rule', mixture_C: float = 1.0,
                 mixture_non_negative: bool = False, mixture_search: bool = False, mixture_pruning: str = 'mixture',
                 mixture_prune_threshold: float = rule_mixture.MIXTURE_PRUNE_THRESHOLD,
                 ordinal_conditions: Union[bool, list] = False, compound_terms: Optional[dict] = None,
                 pareto_min_score_ratio: Optional[float] = 0.8, rule_format: str = 'auto',
                 time_limit: Optional[float] = None) -> None:
        """
        Inits the optimizer with the corresponding parameters.

        Args:
            nRules: number of rules to optimize.
            nAnts: max number of antecedents to use.
            fuzzy_type: FUZZY_SET enum type in fuzzy_sets module. The kind of fuzzy set used.
            tolerance: tolerance for the dominance score of the rules.
            n_linguist_variables: number of linguistic variables per antecedent.
            verbose: if True, prints the progress of the optimization.
            n_linguistic_variables: number of terms per variable (an int, or a list with one count per feature) when the partitions are optimized. Ignored when ``linguistic_variables`` is given: the term counts are then read from those variables, and they may differ between features.
            linguistic_variables: list of fuzzyVariables type. If None (default) the optimization process will init+optimize them. When given, ``n_linguistic_variables`` is ignored.
            domain: list of the limits for each variable. If None (default) the classifier will compute them empirically.
            n_class: number of classes in the problem. If None (default) the classifier will compute it empirically.
            precomputed_rules: MasterRuleBase object. If not None, the classifier will use the rules in the object and ignore the conflicting parameters.
            runner: number of threads used to evaluate candidates. Threads disable the fit-local firing caches (the genotype cache stays, on the main thread), so a serial fit (1, the default) is usually faster; more threads only pay off for an expensive custom loss.
            ds_mode: inference weighting mode: 0 or 'dominance' weights rules by their dominance score, 1 or 'unweighted' uses the firing strengths alone, 2 or 'optimized' lets the genetic search set a weight per rule.
            allow_unknown: what a sample that fires no rule is predicted as. If True, the unknown class (-1, or 'Unknown'); if False (default), the most frequent class of the training data. The genetic objective scores such samples the same way, and explainable_predict reports winning rule -1 for them either way.
            backend: evolutionary backend to use. Options: 'pymoo' (default, CPU) or 'evox' (GPU-accelerated). Install with: pip install ex-fuzzy[evox]
            detect_categorical: if True (default) and no categorical_mask is given, the categorical variables are detected from the data with utils.detect_categorical_mask. Ignored when categorical_mask is given or when linguistic_variables are precomputed.
            n_gen: number of generations of the genetic search. fit can override it for one call.
            pop_size: population size of the genetic search. fit can override it for one call.
            patience: generations without improvement before the search stops early. None runs every generation.
            min_delta: improvement required to reset patience, measured in fitness for GA and in
                the hypervolume of the accumulated Pareto front for NSGA-II.
            pareto_min_score_ratio: fraction of the best positive penalized macro F1 used as the
                lower score bound for NSGA-II stopping. A number in (0, 1), default 0.8. None
                measures the whole front.
            random_state: random seed of the genetic search.
            time_limit: None (default), or the seconds a fit may search, counted from the start of ``fit``: the
                search stops at the end of the first generation that finishes after them (``stopped_by_time_``),
                and the rule base is then finalized. With ``patience=None`` the search spends all of them. fit
                can override it for one call.
            var_prob: crossover probability.
            sbx_eta: eta parameter of the SBX crossover.
            mutation_eta: eta parameter of the polynomial mutation.
            tournament_size: size of the selection tournament.
            algorithm: genetic search to run. 'ga' (default) maximizes one objective, the macro F1 minus the
                class-coverage and compactness penalties. 'nsga2' searches the trade-off between that macro F1
                (with the coverage penalty) and the share of conditions used, and keeps the whole Pareto front:
                ``fit`` selects its solution with the best macro F1 and ``select_pareto_solution`` switches to another.
                'nsga2' needs the pymoo backend and the built-in loss.
            batch_size: None (default) to compute a candidate's firing strengths for all the training samples at
                once, or a number of samples to compute them for at a time, for training sets whose
                samples x rules arrays do not fit in memory. Every candidate is still scored on all the samples and
                gets exactly the same score, so the fit is the same; memory falls and time rises (each candidate
                reads the data two or three times). Needs the built-in loss, Type-1 or interval Type-2 sets and no
                ``candidate_rules``. fit can override it for one call.
            initial_data_fraction: None (default) to score every generation on all the training samples, or the
                share of them, in (0, 1], that the first generation is scored on. The share grows linearly, on
                stratified random subsets that each contain the previous one, to all the samples by
                ``full_data_at``; parents keep the scores of the smaller subsets until then, when the population
                is re-scored and early stopping starts counting. Saves time on large training sets, but changes
                the search, so seeded fits differ from those without it. Needs the pymoo backend and no
                ``candidate_rules``. fit can override it for one call.
            full_data_at: share of ``n_gen``, in (0, 1], after which ``initial_data_fraction`` has grown to all
                the samples; 0.5 (default) reaches them halfway through the search. fit can override it.
            inference: how the rules decide. 'winning_rule' (default): the rule with the largest association
                degree decides (see ``ds_mode``). 'mixture': every rule contributes; the score of class c is
                ``b_c + sum_r W[r, c] * firing_r``, the prediction is the class with the largest score, and the
                weights ``W`` and biases ``b`` are fitted on the training samples after the search, by
                L2-regularised multinomial logistic regression on the rule firing strengths (see
                ``ex_fuzzy.rule_mixture`` and ``fit_mixture``). The weights are then ``mixture_``. ``ds_mode``
                still sets the winning-rule association that the search and its pruning use.
            mixture_C: inverse strength of the L2 penalty on the mixture weights, as in scikit-learn's
                ``LogisticRegression`` (default 1.0).
            mixture_non_negative: if True, every mixture weight is >= 0, so that each rule reads "votes for
                class c with strength w"; if False (default) the weights are unconstrained and relative.
            mixture_search: if True (needs ``inference='mixture'``), the genetic search scores each candidate
                rule base by the macro F1 of the mixture fitted on it, instead of its winning-rule macro F1,
                with the same penalties and the pruning chosen by ``mixture_pruning``. Each candidate then fits a logistic regression, which
                makes the search much slower. Needs the built-in loss, ``algorithm='ga'``, no ``batch_size``,
                ``initial_data_fraction`` or ``candidate_rules``.
            mixture_pruning: how ``mixture_search`` prunes each candidate, and the final model, before its mixture
                is fitted. 'mixture' (default): by the rules' role in the mixture. The weights are fitted on every
                rule, the rules whose largest centred contribution to a class score on a training sample is at
                most ``mixture_prune_threshold`` are deleted, and the weights are fitted again on the survivors
                (``rule_mixture.prune_by_mixture``), so a rule that only lowers some classes stays even though it
                never wins a sample. 'winning_rule': as a winning-rule model, deleting the rules whose dominance
                score is below ``tolerance`` or that never win a training sample correctly. Without
                ``mixture_search`` the rules are always pruned as a winning-rule model.
            mixture_prune_threshold: largest centred contribution, in log-odds, at which ``mixture_pruning='mixture'``
                still deletes a rule (default 0.02; 0 deletes only the rules without any effect: those that never fire,
                repeat the antecedents of an earlier rule, or got equal weights for every class).
            ordinal_conditions: if True, a rule may also state ``x IS at least t`` or ``x IS at most t`` for the
                terms ``t`` of a numerical variable other than its lowest and highest, besides a single term. The
                terms of a variable are ordered as listed, low to high. The condition covers ``t`` and every term
                above (or below) it and has the bounded-sum membership ``min(1, sum of their memberships)``, which
                on a strong partition is the shouldered trapezoid of that range. The term gene of the search
                selects among more options (a variable with n terms offers 3n - 4), so the search space grows.
                A collection of features (names or indexes) gives the conditions to those variables only; each
                must be able to have them (3 or more terms, not categorical), the others keep single terms. With
                True, categorical variables and variables with fewer than 3 terms keep single terms. Type-1 and
                interval Type-2 sets, not combined with ``candidate_rules``. Off by default: encoding, rules,
                printing and fits are then unchanged (``docs/source/ordinal_conditions.rst``).
            compound_terms: None (default), or a mapping from a feature (name or index) to a list of
                ``(name, [terms])`` entries (terms by name or index). Each entry adds one condition to that variable,
                ``x IS <name>``, whose membership is the bounded sum of the listed terms, which need not be
                contiguous: ``('Night', ['Night', 'Evening', 'Late'])`` over cyclic hours, or a union that wraps
                around such as ``[last, first]`` (two shoulders, one at each end of the axis). Each entry needs at
                least 2 distinct terms and not all of the variable's terms, the sets must differ from each other
                and from the ordinal conditions the variable has, or a ``ValueError`` is raised. They work with or
                without ``ordinal_conditions``, with the same restrictions.
            rule_format: how the search and the fitted model store the rules, as in ``rule_import``: 'dense'
                (``rules.RuleSimple``, a code per feature), 'sparse' (``rules.SparseRule``, only the conditions, at
                most ``nAnts`` per rule) or 'auto' (default): sparse when ``nRules`` dense rules over the features
                would take more than ``rules.DENSE_RULES_MAX_BYTES`` (``rules.resolve_rule_format``), so that
                thousands of rules over thousands of features fit in memory. Both give the same fit and the same
                predictions. With 'sparse' the CPU route that scores fixed-partition populations in batches, which
                holds dense rule arrays, is not used; the EvoX device route is, as it holds conditions only.
        """
        rules.resolve_ds_mode(ds_mode)  # Reject unknown modes early; fit resolves the code.
        rules.resolve_rule_format(rule_format, 0, 0)  # Reject unknown formats early; fit resolves 'auto'.
        rule_mixture.check_inference(inference, mixture_C, mixture_search, mixture_pruning, mixture_prune_threshold)
        self.n_gen = n_gen
        self.pop_size = pop_size
        self.patience = patience
        self.min_delta = min_delta
        self.random_state = random_state
        self.time_limit = time_limit
        self.var_prob = var_prob
        self.sbx_eta = sbx_eta
        self.mutation_eta = mutation_eta
        self.tournament_size = tournament_size
        self.algorithm = algorithm
        self.pareto_min_score_ratio = pareto_min_score_ratio
        self.batch_size = batch_size
        self.initial_data_fraction = initial_data_fraction
        self.full_data_at = full_data_at
        self.inference = inference
        self.mixture_C = mixture_C
        self.mixture_non_negative = mixture_non_negative
        self.mixture_search = mixture_search
        self.mixture_pruning = mixture_pruning
        self.mixture_prune_threshold = mixture_prune_threshold
        fs.check_condition_options(ordinal_conditions, compound_terms)
        self.ordinal_conditions = ordinal_conditions
        self.compound_terms = compound_terms
        self.rule_format = rule_format
        # Every constructor argument is kept under its own name, as
        # scikit-learn's get_params, clone and repr require. The attributes
        # below them are the derived state the rest of the library reads.
        self.class_names = class_names
        self.n_linguistic_variables = n_linguistic_variables
        self.linguistic_variables = linguistic_variables
        self.n_class = n_class
        self.precomputed_rules = precomputed_rules

        if precomputed_rules is not None:
            self.nRules = len(precomputed_rules.get_rules())
            self.nAnts = len(precomputed_rules.get_rules()[0])
            self.n_class = len(precomputed_rules)
            self.nclasses_ = len(precomputed_rules.consequent_names)
            self.classes_names = precomputed_rules.consequent_names
            self.rule_base = precomputed_rules
        else:
            self.nRules = nRules
            self.nAnts = nAnts
            self.nclasses_ = n_class
            if not (class_names is None):
                if isinstance(class_names, np.ndarray):
                    self.classes_names = list(class_names)
                else:
                    self.classes_names = class_names
            else:
                self.classes_names = class_names

        self.categorical_mask = categorical_mask
        self.custom_loss = None
        self.verbose = verbose
        self.tolerance = tolerance
        self.ds_mode = ds_mode
        self.allow_unknown = allow_unknown
        self.detect_categorical = detect_categorical
        
        # Initialize evolutionary backend. A backend instance is kept as is,
        # which is how a clone receives this parameter.
        try:
            self.backend = ev_backends.get_backend(backend)
            if verbose:
                print(f"Using evolutionary backend: {self.backend.name()}")
        except ValueError as e:
            warnings.warn(f"{e} Falling back to the pymoo backend.", stacklevel=2)
            self.backend = ev_backends.get_backend('pymoo')

        self.runner = runner
        # A wrapper around ``pool.starmap`` retains the pool.  Keep no pool on
        # an unfitted estimator; the fit decorator owns the temporary runner.
        self.thread_runner = None
        
        if linguistic_variables is not None:
            # If the linguistic variables are precomputed then we act accordingly
            self.lvs = linguistic_variables
            self.n_linguist_variables = [len(lv.linguistic_variable_names()) for lv in self.lvs]
            self.domain = None
            self.fuzzy_type = self.lvs[0].fuzzy_type()

            if self.nAnts > len(linguistic_variables):
                self.nAnts = len(linguistic_variables)
                warnings.warn('The number of antecedents is higher than the number of variables. '
                              'Setting nAnts to the number of linguistic variables. (%d)' % len(linguistic_variables),
                              stacklevel=2)

        else:

            # If not, then we need the parameters sumistered by the user.
            self.lvs = None
            self.fuzzy_type = fuzzy_type
            self.n_linguist_variables = n_linguistic_variables
            self.domain = domain

        self.alpha_ = DEFAULT_COMPACTNESS_WEIGHT
        self.beta_ = DEFAULT_COVERAGE_WEIGHT


    def customized_loss(self, loss_function):
        """
        Function to customize the loss function used for the optimization.

        Args:
            loss_function: function that takes as input the true labels and the predicted labels and returns a float.

        Returns:
            None
        """
        self.custom_loss = loss_function


    @_fit_scoped_thread_runner
    def fit(self, X: np.array, y: np.array, n_gen: int = CONSTRUCTOR, pop_size: int = CONSTRUCTOR,
            checkpoints:int=0, candidate_rules:rules.MasterRuleBase=None, initial_rules:rules.MasterRuleBase=None, random_state: int = CONSTRUCTOR,
            var_prob: float = CONSTRUCTOR, sbx_eta: float = CONSTRUCTOR, mutation_eta: float = CONSTRUCTOR, tournament_size: int = CONSTRUCTOR, checkpoint_path:str='',
            checkpoint_callback: Callable[[int, rules.MasterRuleBase], None] = None,
            patience: Optional[int] = CONSTRUCTOR, min_delta: float = CONSTRUCTOR,
            batch_size: Optional[int] = CONSTRUCTOR, initial_data_fraction: Optional[float] = CONSTRUCTOR,
            full_data_at: float = CONSTRUCTOR, time_limit: Optional[float] = CONSTRUCTOR,
            record_incumbents: bool = False):
        """
        Fits a fuzzy rule based classifier using a genetic algorithm to the given data.

        The search settings (n_gen, pop_size, patience, min_delta, random_state, var_prob, sbx_eta,
        mutation_eta, tournament_size, batch_size, initial_data_fraction, full_data_at and time_limit) default
        to the values given to the constructor; passing them here overrides them for this fit only.

        With a ``time_limit`` or ``record_incumbents``, ``search_log_`` holds, for every generation, its index,
        the seconds since the start of ``fit`` at its end and the performance (1 - loss) of the solution the
        search would return if it stopped there.

        Args:
            X: numpy array samples x features
            y: labels. integer array samples (x 1)
            n_gen: integer. Number of generations to run the genetic algorithm.
            pop_size: integer. Population size for each gneration.
            checkpoints: integer. Number of checkpoints to save the best rulebase found so far.
            candidate_rules: if these rules exist, the optimization process will choose the best rules from this set. If None (default) the rules will be generated from scratch.
            initial_rules: if these rules exist, the optimization process will start from this set. If None (default) the rules will be generated from scratch.
            random_state: integer. Random seed for the optimization process.
            var_prob: float. Probability of crossover for the genetic algorithm.
            sbx_eta: float. Eta parameter for the SBX crossover.
            checkpoint_path: string. Path to save the checkpoints. If None (default) the checkpoints will be saved in the current directory.
            mutation_eta: float. Eta parameter for the polynomial mutation.
            tournament_size: integer. Size of the tournament for the genetic algorithm.
            checkpoint_callback: function. Callback function that get executed at each checkpoint ('checkpoints' must be greater than 0), its arguments are the generation number and the rule_base of the checkpoint.
            patience: integer. Generations without improvement before stopping. Default is 10. Use None to run all generations.
            min_delta: float. Improvement required to reset patience, measured in fitness for GA and in
                the hypervolume of the accumulated Pareto front for NSGA-II. Default is 1e-4.
            batch_size: None to compute firing strengths for all the samples at once, or the number of samples to
                compute them for at a time; see the constructor.
            initial_data_fraction: None, or the share of the samples the first generation is scored on, growing
                to all of them by ``full_data_at``; see the constructor.
            full_data_at: share of the generations after which every sample is used; see the constructor.
            time_limit: seconds the search may run, counted from the start of this call; see the constructor.
            record_incumbents: also keep, in ``incumbents_``, every solution the search would have returned had
                it stopped at some generation (each change of its best solution, or of the first solution of
                the front with ``algorithm='nsga2'``), finalized into a classifier of its own after the search,
                so that one search gives the model of every shorter budget. Each entry has the ``generation``,
                the ``seconds`` since the start of ``fit`` at its end, its ``performance``, the
                ``finalize_seconds`` its finalization took and the ``model``: a classifier like this one with that
                rule base (None for the last entry, which is this classifier). The search of a shorter run with
                the same seed (``n_gen`` up to that generation, ``patience=None``) returns the same rule base,
                unless ``initial_data_fraction`` makes the data schedule depend on ``n_gen``.

        Returns:
            the fitted classifier.
        """
        n_gen, pop_size = _resolve(n_gen, self.n_gen), _resolve(pop_size, self.pop_size)
        random_state = _resolve(random_state, self.random_state)
        var_prob, sbx_eta = _resolve(var_prob, self.var_prob), _resolve(sbx_eta, self.sbx_eta)
        mutation_eta = _resolve(mutation_eta, self.mutation_eta)
        tournament_size = _resolve(tournament_size, self.tournament_size)
        patience, min_delta = _resolve(patience, self.patience), _resolve(min_delta, self.min_delta)
        fit_start = time.perf_counter()
        batch_size = _resolve(batch_size, self.batch_size)
        initial_data_fraction = _resolve(initial_data_fraction, self.initial_data_fraction)
        full_data_at = _resolve(full_data_at, self.full_data_at)
        time_limit = _resolve(time_limit, self.time_limit)
        if time_limit is not None and not (isinstance(time_limit, (int, float, np.integer, np.floating))
                                           and time_limit > 0):
            raise ValueError(f'time_limit must be None or a positive number of seconds, got {time_limit!r}.')
        deadline = None if time_limit is None else fit_start + float(time_limit)
        _check_no_missing(X)
        ds_mode = rules.resolve_ds_mode(self.ds_mode)
        if patience is not None and patience <= 0:
            patience = None
        min_delta = max(0.0, float(min_delta))
        if self.algorithm not in ('ga', 'nsga2'):
            raise ValueError(f"Unknown algorithm {self.algorithm!r}. Use 'ga' or 'nsga2'.")
        pareto = self.algorithm == 'nsga2'
        if pareto and not isinstance(self.backend, ev_backends.PyMooBackend):
            raise ValueError("algorithm='nsga2' needs the pymoo backend.")
        if pareto and self.custom_loss is not None:
            raise ValueError("algorithm='nsga2' optimizes the built-in objectives; it cannot use a custom loss.")
        score_ratio = self.pareto_min_score_ratio
        if pareto and score_ratio is not None and (
                not isinstance(score_ratio, (int, float, np.integer, np.floating)) or not 0 < score_ratio < 1):
            raise ValueError('pareto_min_score_ratio must be None or a number in (0, 1).')
        if batch_size is not None and self.custom_loss is not None:
            raise ValueError('batch_size scores the built-in objective; a custom loss sees every sample at once.')
        if batch_size is not None and candidate_rules is not None:
            raise ValueError('batch_size cannot be combined with candidate_rules.')
        if initial_data_fraction is not None and not isinstance(self.backend, ev_backends.PyMooBackend):
            raise ValueError('initial_data_fraction needs the pymoo backend.')
        if initial_data_fraction is not None and candidate_rules is not None:
            raise ValueError('initial_data_fraction cannot be combined with candidate_rules.')
        conditions_requested = fs.conditions_requested(self.ordinal_conditions, self.compound_terms)
        if conditions_requested and candidate_rules is not None:
            raise ValueError('ordinal_conditions and compound_terms search the conditions of the rules; they cannot be '
                             'combined with candidate_rules, which only chooses among given rules.')
        rule_mixture.check_inference(self.inference, self.mixture_C, self.mixture_search, self.mixture_pruning,
                                     self.mixture_prune_threshold)
        if self.mixture_search:
            conflicts = [name for name, value in (
                ('a custom loss', self.custom_loss is not None), ("algorithm='nsga2'", pareto),
                ('batch_size', batch_size is not None), ('initial_data_fraction', initial_data_fraction is not None),
                ('candidate_rules', candidate_rules is not None)) if value]
            if conflicts:
                raise ValueError('mixture_search replaces the built-in objective; it cannot be combined with '
                                 + ', '.join(conflicts) + '.')

        # Detected before X loses its column dtypes below.
        categorical_mask = self.categorical_mask
        if categorical_mask is None and self.detect_categorical and self.lvs is None:
            from . import utils
            detected = utils.detect_categorical_mask(X)
            if np.any(detected > 0):
                categorical_mask = detected
                if self.verbose:
                    print('Detected categorical variables: ' + str(np.flatnonzero(detected).tolist()))

        if isinstance(X, pd.DataFrame):
            lvs_names = list(X.columns)
            X = X.values
        else:
            lvs_names = [str(ix) for ix in range(X.shape[1])]
        self.n_features_in_ = X.shape[1]

        y = np.asarray(y)
        if y.ndim > 1:
            y = np.ravel(y)
        if self.classes_names is None:
            self.classes_names = [aux for aux in np.unique(y)]

        if self.nclasses_ is None:
            self.nclasses_ = len(self.classes_names)

        # The search works on consequent indexes; predict maps them back.
        y = self._encode_labels(y)
        ordinal = {}  # passed only when asked for, so that the default call is the one of 3.4.0
        if fs.conditions_requested(self.ordinal_conditions, None):
            ordinal['ordinal_conditions'] = self.ordinal_conditions
        if self.compound_terms:
            ordinal['compound_terms'] = self.compound_terms
        # mixture_search scores every candidate as a mixture of rules; the problem is otherwise the same.
        problem_class = _MixtureSearchProblem if self.mixture_search else FitRuleBase

        if candidate_rules is None:
            if initial_rules is not None:
                self.fuzzy_type = initial_rules.fuzzy_type()
                self.n_linguist_variables = initial_rules.n_linguistic_variables()
                self.domain = [fv.domain() for fv in initial_rules[0].antecedents]
                self.nRules = len(initial_rules.get_rules())
                self.nAnts = len(initial_rules.get_rules()[0])
                # Use linguistic variables from the initial rules (don't optimize memberships)
                if self.lvs is None:
                    self.lvs = initial_rules[0].antecedents

            if self.lvs is None:
                # Check if self.n_linguist_variables is a list or a single value.
                if isinstance(self.n_linguist_variables, int):
                    self.n_linguist_variables = [self.n_linguist_variables for _ in range(X.shape[1])]
                
                if self.nAnts > X.shape[1]:
                    self.nAnts = X.shape[1]
                    warnings.warn('The number of antecedents is higher than the number of variables. '
                                  'Setting nAnts to the number of variables. (%d)' % X.shape[1], stacklevel=2)

                # If Fuzzy variables need to be optimized.
                problem = problem_class(X, y, nRules=self.nRules, nAnts=self.nAnts, tolerance=self.tolerance, n_classes=len(np.unique(y)),
                                    n_linguistic_variables=self.n_linguist_variables, fuzzy_type=self.fuzzy_type, domain=self.domain, thread_runner=self.thread_runner,
                                    alpha=self.alpha_, beta=self.beta_, ds_mode=ds_mode, categorical_mask=categorical_mask,
                                    allow_unknown=self.allow_unknown, backend_name=self.backend.name(), var_names=lvs_names,
                                    pareto=pareto, batch_size=batch_size, rule_format=self.rule_format, **ordinal)
            else:
                # If Fuzzy variables are already precomputed.
                problem = problem_class(X, y, nRules=self.nRules, nAnts=self.nAnts, n_classes=len(np.unique(y)),
                                    linguistic_variables=self.lvs, domain=self.domain, tolerance=self.tolerance, thread_runner=self.thread_runner,
                                    alpha=self.alpha_, beta=self.beta_, ds_mode=ds_mode,
                                    allow_unknown=self.allow_unknown, backend_name=self.backend.name(), var_names=lvs_names,
                                    pareto=pareto, batch_size=batch_size, rule_format=self.rule_format, **ordinal)
        else:
            self.fuzzy_type = candidate_rules.fuzzy_type()
            self.n_linguist_variables = candidate_rules.n_linguistic_variables()
            problem = ExploreRuleBases(X, y, n_classes=len(np.unique(y)), candidate_rules=candidate_rules, thread_runner=self.thread_runner, nRules=self.nRules,
                                       alpha=self.alpha_, beta=self.beta_, pareto=pareto)

        if pareto:
            problem._pareto_min_score_ratio = score_ratio
        if self.custom_loss is not None:
            problem.fitness_func = self.custom_loss
        if self.mixture_search:
            problem.mixture_objective = rule_mixture.MixtureObjective(
                self.mixture_C, self.mixture_non_negative, problem._max_conditions,
                pruning=self.mixture_pruning, threshold=self.mixture_prune_threshold)

        data_schedule = None
        if initial_data_fraction is not None:
            from ._growing_data import GrowingData
            data_schedule = GrowingData(problem, initial_data_fraction, full_data_at, n_gen, random_state)

        # Prepare initial population
        if initial_rules is None:
            rules_gene = None  # Will use default random sampling
        else:
            rules_gene = problem.encode_rulebase(initial_rules, self.lvs is None)
            rules_gene = (np.ones((pop_size, len(rules_gene))) * rules_gene).astype(int)

        from ._fitness import _fitness_cache_scope, _mixture_genotype_scope, _runner_cache_scope
        # Only a built-in serial search has a private, stable fit context for
        # the fit-local caches. Keep callbacks, custom losses/backends and
        # workers on their existing evaluation path. EvoX scores whole
        # generations through the same cached routes, so it qualifies as well.
        cache_enabled = (type(problem) is FitRuleBase and self.custom_loss is None and not self.mixture_search
                         and type(self.backend) in (ev_backends.PyMooBackend,
                                                    ev_backends.EvoXBackend)
                         and self.thread_runner is None)
        # With the threads of ``runner`` the workers must not share a mutable cache, so only the genotypes are
        # remembered, and on the main thread: the runner is handed the ones not scored before. A runner the caller
        # gives (``thread_runner``) may be anywhere, and keeps scoring every candidate it is handed.
        runner_cache_enabled = (type(problem) is FitRuleBase and self.custom_loss is None and not self.mixture_search
                                and type(self.backend) is ev_backends.PyMooBackend
                                and getattr(self.thread_runner, '_owned_by_fit', False))
        # A mixture search remembers the chromosomes it decoded (main thread only: a runner's workers would share it).
        mixture_genotypes_enabled = self.mixture_search and self.thread_runner is None

        # The anytime record: every generation's best, and the incumbents to finalize after the search.
        search_log, incumbents = [], []
        on_generation = None
        if time_limit is not None or record_incumbents:
            def on_generation(generation: int, individual: np.ndarray, loss: float) -> None:
                seconds = time.perf_counter() - fit_start
                search_log.append((generation, seconds, 1.0 - loss))
                if record_incumbents and (not incumbents or not np.array_equal(incumbents[-1]['gene'], individual)):
                    incumbents.append(dict(generation=generation, seconds=seconds, performance=1.0 - loss,
                                           gene=np.array(individual)))

        # Use backend for optimization
        if checkpoints > 0:
            # Checkpoint mode - delegate to backend if supported
            if self.backend.name() == 'pymoo':
                # Define checkpoint handler
                def handle_checkpoint(gen: int, best_individual: np.array):
                    rule_base = problem._construct_ruleBase(best_individual, self.fuzzy_type)
                    eval_performance = evr.evalRuleBase(rule_base, np.array(X), y)
                    eval_performance.add_full_evaluation()
                    rule_base.purge_rules(self.tolerance)
                    rule_base.rename_cons(self.classes_names)
                    checkpoint_rules = rule_base.print_rules(True, bootstrap_results=True)
                    
                    if checkpoint_callback is None:
                        with open(os.path.join(checkpoint_path, "checkpoint_" + str(gen)), "w") as f:
                            f.write(checkpoint_rules)
                    else:
                        checkpoint_callback(gen, rule_base)
                
                # Call backend's checkpoint optimization. The genotype cache is the one of the other branch, except
                # with a growing subset of the samples: the cache keeps scores of earlier subsets, which this branch
                # never did.
                with _fitness_cache_scope(problem, cache_enabled and data_schedule is None, pop_size), \
                        _runner_cache_scope(problem, runner_cache_enabled, pop_size), \
                        _mixture_genotype_scope(problem, mixture_genotypes_enabled):
                    result = self.backend.optimize_with_checkpoints(
                        problem=problem,
                        n_gen=n_gen,
                        pop_size=pop_size,
                        random_state=random_state,
                        verbose=self.verbose,
                        checkpoint_freq=checkpoints,
                        checkpoint_callback=handle_checkpoint,
                        var_prob=var_prob,
                        sbx_eta=sbx_eta,
                        mutation_eta=mutation_eta,
                        tournament_size=tournament_size,
                        sampling=rules_gene,
                        patience=patience,
                        min_delta=min_delta,
                        algorithm=self.algorithm,
                        data_schedule=data_schedule,
                        deadline=deadline,
                        on_generation=on_generation
                    )
                
                best_individual = result['X']
                self.performance = 1 - result['F']
            else:
                # EvoX or other backends: checkpoints not supported
                warnings.warn(f"Checkpoints are not yet supported with {self.backend.name()} backend. "
                              "Running without checkpoints.", stacklevel=2)
                with _fitness_cache_scope(problem, cache_enabled, pop_size), \
                        _mixture_genotype_scope(problem, mixture_genotypes_enabled):
                    result = self.backend.optimize(
                        problem=problem,
                        n_gen=n_gen,
                        pop_size=pop_size,
                        random_state=random_state,
                        verbose=self.verbose,
                        var_prob=var_prob,
                        sbx_eta=sbx_eta,
                        mutation_eta=mutation_eta,
                        tournament_size=tournament_size,
                        sampling=rules_gene,
                        patience=patience,
                        min_delta=min_delta,
                        algorithm=self.algorithm,
                        data_schedule=data_schedule,
                        deadline=deadline,
                        on_generation=on_generation
                    )
                
                best_individual = result['X']
                self.performance = 1 - result['F']
        else:
            # Normal optimization without checkpoints
            with _fitness_cache_scope(problem, cache_enabled, pop_size), \
                    _runner_cache_scope(problem, runner_cache_enabled, pop_size), \
                    _mixture_genotype_scope(problem, mixture_genotypes_enabled):
                result = self.backend.optimize(
                    problem=problem,
                    n_gen=n_gen,
                    pop_size=pop_size,
                    random_state=random_state,
                    verbose=self.verbose,
                    var_prob=var_prob,
                    sbx_eta=sbx_eta,
                    mutation_eta=mutation_eta,
                    tournament_size=tournament_size,
                    sampling=rules_gene,
                    patience=patience,
                    min_delta=min_delta,
                    algorithm=self.algorithm,
                    data_schedule=data_schedule,
                    deadline=deadline,
                    on_generation=on_generation
                )
            
            best_individual = result['X']
            self.performance = 1 - result['F']
        # The stored result must not keep (or pickle) the training data through pymoo's problem.
        self.optimization_result_ = ev_backends.release_problem_data(result)
        self.n_generations_run_ = result.get('n_gen_run', n_gen)
        self.stopped_early_ = result.get('stopped_early', False)
        self.stopped_by_time_ = result.get('stopped_by_time', False)
        self.search_log_ = None
        if on_generation is not None:
            columns = list(zip(*search_log)) if search_log else [(), (), ()]
            self.search_log_ = {key: np.array(values) for key, values in
                                zip(('generation', 'seconds', 'performance'), columns)}
        self.incumbents_ = None

        # X was converted to an array above, keeping the column names.
        self.X = X
        self.var_names = lvs_names

        searched_partitions = self.lvs is None
        start = time.perf_counter()
        self.rule_base, self.eval_performance = self._finalized_rule_base(problem, best_individual, X, y)
        # With ordinal or compound conditions the rules refer to the variables of the fit (copies that offer
        # them), which the p-value and bootstrapping tools read from ``lvs``.
        self.lvs = self.rule_base.rule_bases[0].antecedents if (searched_partitions or conditions_requested) else self.lvs

        self.rule_base.rename_cons(self.classes_names)
        self.mixture_ = None
        if self.inference == 'mixture':
            self._fit_mixture_indexes(X, y)
        finalize_seconds = time.perf_counter() - start
        self.pareto_front_ = None
        self.pareto_index_ = None
        if result.get('front') is not None:
            self._store_pareto_front(problem, result['front'], X, y, searched_partitions)
        if record_incumbents:
            self.incumbents_ = self._finalized_incumbents(problem, incumbents, best_individual, finalize_seconds,
                                                          X, y, searched_partitions or conditions_requested)
        return self


    def _finalized_incumbents(self, problem, incumbents: list, best_individual: np.ndarray,
                              finalize_seconds: float, X: np.ndarray, y: np.ndarray, own_variables: bool) -> list:
        """The incumbents of the search, each finalized into a classifier of its own (see ``fit``)."""
        out = []
        for position, entry in enumerate(incumbents):
            gene = entry.pop('gene')
            if position == len(incumbents) - 1 and np.array_equal(gene, best_individual):
                out.append(dict(entry, finalize_seconds=finalize_seconds, model=None))
                continue
            start = time.perf_counter()
            snapshot = copy.copy(self)
            snapshot.rule_base, snapshot.eval_performance = self._finalized_rule_base(problem, gene, X, y)
            if own_variables:
                snapshot.lvs = snapshot.rule_base.rule_bases[0].antecedents
            snapshot.rule_base.rename_cons(self.classes_names)
            snapshot.mixture_ = None
            if self.inference == 'mixture':
                snapshot._fit_mixture_indexes(X, y)
            snapshot.performance = entry['performance']
            snapshot.n_generations_run_ = entry['generation'] + 1
            snapshot.pareto_front_ = snapshot.pareto_index_ = snapshot.incumbents_ = None
            out.append(dict(entry, finalize_seconds=time.perf_counter() - start, model=snapshot))
        return out


    def _finalized_rule_base(self, problem, gene: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple:
        """Decode ``gene``, then prune and evaluate its rule base as a fitted model."""
        rule_base = problem._construct_ruleBase(gene, self.fuzzy_type)
        # One array object for the evaluator, the pruning and the probability weights: the firing scope compares
        # the data by identity, so a copy (as ``np.array`` makes) is never served from it, and each finalized model
        # would keep a private copy of the training data.
        X = np.asarray(X)
        # Finalization requests the same firing strengths repeatedly while it
        # computes rule weights, pruning accuracy, and the public metrics. Reuse
        # fixed-partition memberships from the problem; for the one selected
        # optimized partition, compute them once. Both temporary memberships and
        # firing matrices are released before optional resampling or fit return.
        finalization_truth = getattr(problem, '_precomputed_truth', None)
        if (finalization_truth is None and type(problem) is FitRuleBase
                and rule_base.get_rules()):
            # Only the features some rule reads are fuzzified (the others get an empty entry no rule indexes), as
            # prediction does: pruning later removes rules, so it can only shrink this set.
            used = rule_base._shared_used_features()
            finalization_truth = (rules.compute_antecedents_memberships(rule_base.antecedents, X) if used is None
                                  else rules._used_antecedents_memberships(rule_base.antecedents, X, used))
        evaluation = evr.evalRuleBase(rule_base, X, y, precomputed_truth=finalization_truth)
        try:
            with rule_base._firing_cache_scope():
                # Pruning needs per-rule dominance scores and winning-rule
                # accuracy, but not the global MCC/accuracy. The latter is
                # computed after pruning and is the public final evaluation.
                evaluation.add_rule_weights()
                evaluation.add_classification_metrics()
                if self.mixture_search and self.mixture_pruning == 'mixture':
                    # The pruning the search scored each candidate with; fit refits the survivors' weights.
                    rule_mixture.prune_by_mixture(
                        rule_base, X, y, len(rule_base.get_rulebases()), self.mixture_C,
                        self.mixture_non_negative, self.mixture_prune_threshold, finalization_truth)
                else:
                    rule_base.purge_rules(self.tolerance)
                # A Type-1 survivor's support, confidence and score are those it had before pruning: each reads its
                # own firing column and the labels, and a column sums the same whatever rules were removed (checked
                # bit for bit on random rule bases, see tests). A Type-2 column is a strided (n, 2) view, whose
                # sum depends on the number of rules, so those weights are computed again.
                evaluation.add_full_evaluation(weights_done=rule_base.fuzzy_type() == fs.FUZZY_SETS.t1)
                # The weights of predict_proba, on the beliefs of the final rules (see ``_proba``).
                rule_base.proba_weights = _proba.fit_belief_weights(
                    _class_beliefs(rule_base.compute_association_degrees(X, finalization_truth),
                                   rule_base.get_consequents(), self.nclasses_), y)
        finally:
            evaluation.precomputed_truth = None
        return rule_base, evaluation


    def _store_pareto_front(self, problem, front: dict, X: np.ndarray, y: np.ndarray,
                            searched_partitions: bool) -> None:
        """Finalize every solution of the Pareto front; the first one is the fitted model."""
        self.pareto_front_ = []
        for index, (gene, objectives) in enumerate(zip(front['X'], front['F'])):
            if index == 0:
                rule_base, evaluation = self.rule_base, self.eval_performance
            else:
                rule_base, evaluation = self._finalized_rule_base(problem, gene, X, y)
                rule_base.rename_cons(self.classes_names)
            survivors = rule_base.get_rules()
            self.pareto_front_.append(dict(
                fitness=float(1 - objectives[0]),
                rules=len(survivors),
                conditions=int(sum(rules.rule_length(rule) for rule in survivors)),
                rule_base=rule_base,
                evaluation=evaluation,
                partitions=rule_base.rule_bases[0].antecedents if searched_partitions else None))
        self.pareto_index_ = 0


    def select_pareto_solution(self, index: int) -> 'BaseFuzzyRulesClassifier':
        """
        Make the classifier use another solution of the Pareto front found with ``algorithm='nsga2'``.

        ``pareto_front_`` lists the solutions from the best macro F1 on the training data, the one ``fit``
        selects, to the most compact. Each entry holds its training ``fitness`` (macro F1 minus the
        class-coverage penalty), its number of ``rules`` and ``conditions``, and the fitted ``rule_base``.

        Args:
            index: position of the solution in ``pareto_front_``; negative indexes count from the end.

        Returns:
            the classifier.

        Raises:
            ValueError: if the classifier has no Pareto front or ``index`` is out of range.
        """
        front = getattr(self, 'pareto_front_', None)
        if not front:
            raise ValueError("No Pareto front: fit the classifier with algorithm='nsga2' first.")
        if not -len(front) <= index < len(front):
            raise ValueError(f'index must be in [{-len(front)}, {len(front)}), got {index}.')
        solution = front[index]
        self.rule_base = solution['rule_base']
        self.eval_performance = solution['evaluation']
        self.performance = solution['fitness']
        if solution['partitions'] is not None:
            self.lvs = solution['partitions']
        self.pareto_index_ = index % len(front)
        return self


    def _encode_labels(self, y: np.ndarray) -> np.ndarray:
        """
        Maps the training labels to consequent indexes, in the order of classes_names, and sets classes_.

        Args:
            y: array with the labels.

        Returns:
            integer array with the consequent index of each label.

        Raises:
            ValueError: if a label is neither a class name nor a consequent index.
        """
        names = self.classes_names
        lookup = {}
        for index, name in enumerate(names):
            lookup.setdefault(name, index)
        try:
            encoded = np.fromiter((lookup[label] for label in y), dtype=int, count=len(y))
        except KeyError:
            pass
        else:
            self.classes_ = np.asarray(names)
            return encoded

        # Integer labels with class_names given as their display names.
        numeric = y.dtype.kind in 'biuf' and (y.size == 0 or (np.all(np.floor(y) == y)
                                                             and y.min() >= 0 and y.max() < len(names)))
        if numeric:
            self.classes_ = np.arange(len(names))
            return y.astype(int)
        unknown = sorted({str(label) for label in y if label not in lookup})
        raise ValueError(f'Labels {unknown} are not among the class names {list(names)}.')


    def _decode_predictions(self, indexes: np.ndarray) -> np.ndarray:
        """
        Maps consequent indexes to the labels the classifier was fitted with.

        Samples without a firing rule (-1) stay -1 for numeric labels and become 'Unknown' otherwise.
        A classifier without fitted classes_ (built from precomputed rules) returns the indexes unchanged.

        Args:
            indexes: array with the consequent index of each sample.

        Returns:
            array with the label of each sample.
        """
        classes = getattr(self, 'classes_', None)
        indexes = np.asarray(indexes)
        if classes is None or indexes.dtype.kind not in 'biuf':
            return indexes
        indexes = indexes.astype(int)
        known = indexes >= 0
        labels = classes[np.where(known, indexes, 0)]
        if known.all():
            return labels
        unknown = -1 if classes.dtype.kind in 'biuf' else 'Unknown'
        return np.where(known, labels, unknown)


    def print_rule_bootstrap_results(self) -> None:
        """
        Prints the bootstrap results for each rule.
        """
        self.rule_base.print_rule_bootstrap_results()
    


    def p_value_validation(self, X: np.array, y: np.array, bootstrap_size: int = 100, random_state=None) -> None:
        """
        Computes the permutation and bootstrapping p-values for the classifier and its rules, after fitting.

        The fitted rules are kept fixed, so the p-values are valid only on data the classifier was not fitted
        on: pass held-out samples, as for :meth:`calibrate_proba`. On the training data they are naive: the rules
        were chosen on those samples, so they look significant even on random labels (see
        ``ex_fuzzy.permutation_test``). To use every sample for fitting instead, calibrate the rules against
        refits on shuffled labels with ``ex_fuzzy.rule_protocol.label_null_report``.

        Sets ``p_value_class_structure`` and ``p_value_feature_coalitions`` on the classifier and, on every rule,
        ``boot_p_value``, ``boot_confidence_interval`` and ``boot_support_interval``.

        Example:
            >>> clf.fit(X_train, y_train)
            >>> clf.p_value_validation(X_cal, y_cal)

        Args:
            X: held-out samples.
            y: their labels, as given to ``fit``.
            bootstrap_size: integer. Number of bootstraps samples to use.
            random_state: seed of the permutations.
        """
        X = X.values if hasattr(X, 'values') else np.asarray(X)
        _check_no_missing(X)
        y = self._encode_labels(np.asarray(getattr(y, 'values', y)))
        self.p_value_class_structure, self.p_value_feature_coalitions = \
            self.eval_performance.p_permutation_classifier_validation(X=X, y=y, random_state=random_state)

        self.eval_performance.p_bootstrapping_rules_validation(bootstrap_size, X=X, y=y)


    def load_master_rule_base(self, rule_base: rules.MasterRuleBase) -> None:
        """
        Loads a master rule base to be used in the prediction process.

        Args:
            rule_base: ruleBase object.

        Returns:
            None
        """
        self.rule_base = rule_base
        self.nRules = len(rule_base.get_rules())
        self.nAnts = len(rule_base.get_rules()[0])
        self.nclasses_ = len(rule_base)
        
    
    def explainable_predict(self, X: np.array, out_class_names=False) -> np.array:
        """
        Returns the predicted class for each sample, with the winning rule, its association degree and confidence interval.

        Args:
            X: np array samples x features.
            out_class_names: if True, the predictions are the consequent names instead of the fitted labels.

        Returns:
            an ExplainedPrediction named tuple: predictions, winning rules, winning association degrees and confidence intervals.
        """
        if self.inference == 'mixture':
            raise ValueError("Under inference='mixture' no single rule decides a prediction; "
                             'use mixture_contributions(X) for the share of each rule in each class score.')
        try:
            X = X.values  # If X was a pandas dataframe
        except AttributeError:
            pass
        _check_no_missing(X)
        prediction, winners, association, confidence = self.rule_base.explainable_predict(
            X, out_class_names=out_class_names)
        if not out_class_names:
            prediction = self._decode_predictions(prediction)
        return rules.ExplainedPrediction(prediction, winners, association, confidence)


    def forward(self, X: np.array, out_class_names=False) -> np.array:
        """

        Returns the predicted class for each sample.

        Args:
            X: np array samples x features.
            out_class_names: if True, the output will be the consequent names instead of the fitted labels.

        Returns:
            np array samples (x 1) with the predicted class.
        """
        try:
            X = X.values  # If X was a pandas dataframe
        except AttributeError:
            pass
        _check_no_missing(X)

        if self.inference == 'mixture':
            mixture = self._fitted_mixture()
            indexes = mixture.predict(rule_mixture.rule_firing(self.rule_base, X),
                                      allow_unknown=self.rule_base.allow_unknown)
            if out_class_names:
                names = np.empty(len(self.rule_base.consequent_names) + 1, dtype=object)
                names[:-1] = self.rule_base.consequent_names
                names[-1] = 'Unknown'
                return np.array(names[indexes].tolist())
            return self._decode_predictions(indexes)
        if out_class_names:
            return self.rule_base.winning_rule_predict(X, out_class_names=True)
        return self._decode_predictions(self.rule_base.winning_rule_predict(X))


    def predict(self, X: np.array, out_class_names=False) -> np.array:
        """
        Returns the predicted class for each sample.

        A fitted classifier predicts the labels it was fitted with (see ``classes_``). Samples where
        no rule fires get the most frequent training class, or, with ``allow_unknown=True``, -1 for
        numeric labels and 'Unknown' otherwise. A classifier built from precomputed rules predicts
        consequent indexes. With ``inference='mixture'`` the prediction is the class with the largest
        mixture score (see ``mixture_scores``); a sample that fires no rule then gets the class of the
        largest bias, or the unknown class with ``allow_unknown=True``.

        Args:
            X: np array samples x features.
            out_class_names: if True, the output will be the consequent names instead of the fitted labels.

        Returns:
            np array samples (x 1) with the predicted class.
        """
        return self.forward(X, out_class_names=out_class_names)
    

    def predict_proba_rules(self, X: np.array, truth_degrees:bool=True) -> np.array:
        """
        Returns the predicted class probabilities for each sample.

        Args:
            X: np array samples x features.
            truth_degrees: if True, the output will be the truth degrees of the rules. If false, will return the association degrees i.e. the truth degree multiplied by the weights/dominance of the rules. (depending on the inference mode chosen)

        Returns:
            np array samples x classes with the predicted class probabilities.
        """
        try:
            X = X.values  # If X was a pandas dataframe
        except AttributeError:
            pass
        _check_no_missing(X)

        if truth_degrees:
            return self.rule_base.compute_firing_strengths(X)
        else:
            return self.rule_base.compute_association_degrees(X)


    def predict_membership_class(self, X: np.array) -> np.array:
        """
        Returns the predicted class memberships for each sample.

        Args:
            X: np array samples x features.

        Returns:
            np array samples x classes with the predicted class probabilities.
        """
        try:
            X = X.values  # If X was a pandas dataframe
        except AttributeError:
            pass
        _check_no_missing(X)

        return _class_beliefs(self.rule_base.compute_association_degrees(X), self.rule_base.get_consequents(),
                              self.nclasses_)
    

    def predict_proba(self, X:np.array) -> np.array:
        """
        Returns the predicted class probabilities for each sample.

        The class beliefs (``predict_membership_class``: the largest association degree of the rules of each
        class) become ``softmax(share_weight * share + strength_weight * beliefs)``, where ``share`` is the
        beliefs divided by their sum and the two weights are ``rule_base.proba_weights`` (see
        :mod:`ex_fuzzy._proba`). ``fit`` fits them on the training data, and ``calibrate_proba`` refits
        them on other data. The predicted class is the one with the largest belief either way. Rule bases
        without weights (fitted before they existed) divide the beliefs by their sum, which gives 0 to every
        class without a firing rule. Samples where no rule fires get the class distribution of
        the training data (``rule_base.class_priors``), or a uniform one for rule bases without it.

        With ``inference='mixture'`` they are ``softmax(mixture_scores(X))``: the class probabilities of the
        fitted logistic model on data like its training data. They are not calibrated probabilities, and
        the class-aware sampling of the training data (if any) shifts them.

        Args:
            X: np array samples x features.

        Returns:
            np array samples x classes with the predicted class probabilities.
        """
        if self.inference == 'mixture':
            return self._fitted_mixture().softmax(self._mixture_firing(X))
        return _proba.belief_probabilities(self.predict_membership_class(X), self.rule_base.class_priors,
                                           getattr(self.rule_base, 'proba_weights', None))


    def calibrate_proba(self, X: np.array, y: np.array) -> 'BaseFuzzyRulesClassifier':
        """
        Refits the weights of ``predict_proba`` on ``(X, y)``, keeping the rules.

        ``fit`` already fits them on the training data, which is normally enough; held-out data guards
        against rules that look surer on the data they were fitted to. Refitting changes no prediction,
        only how confident the probabilities are. The cost is one inference pass over ``X``.

        Args:
            X: np array samples x features.
            y: label of each sample, among the classes the classifier was fitted with.

        Returns:
            the classifier.
        """
        X, indexes = self._label_indexes(X, y)
        self.rule_base.proba_weights = _proba.fit_belief_weights(self.predict_membership_class(X), indexes)
        return self


    def fit_mixture(self, X: np.array, y: np.array) -> 'BaseFuzzyRulesClassifier':
        """
        Fits the mixture weights of ``inference='mixture'`` on the current rules, which stay as they are.

        ``fit`` calls it after the search. Call it to give the rules of an already fitted (or loaded)
        classifier a mixture, after ``set_params(inference='mixture')`` (or ``model.inference = 'mixture'``
        for a classifier pickled by a version that lacks some constructor arguments, where ``set_params``
        fails), or again after the rules change (for example after ``select_pareto_solution``). Labels are those the classifier was fitted with
        (``classes_``), or consequent indexes for a classifier built from precomputed rules. Use the
        training data only: the weights are fitted parameters of the model.

        Args:
            X: np array samples x features.
            y: label of each sample.

        Returns:
            the classifier.
        """
        rule_mixture.check_inference(self.inference, self.mixture_C, self.mixture_search)
        if self.inference != 'mixture':
            raise ValueError("fit_mixture fits the weights of inference='mixture'; "
                             "set it first, e.g. set_params(inference='mixture').")
        X, indexes = self._label_indexes(X, y)
        self._fit_mixture_indexes(X, indexes)
        return self


    def _label_indexes(self, X, y) -> tuple:
        """``X`` as an array and the consequent index of each label of ``y``, by the fitted ``classes_``."""
        try:
            X = X.values  # If X was a pandas dataframe
        except AttributeError:
            pass
        _check_no_missing(X)
        y = np.ravel(np.asarray(y))
        if len(y) != len(X):
            raise ValueError(f'X has {len(X)} samples and y {len(y)}.')
        classes = getattr(self, 'classes_', None)
        if classes is None:
            indexes = y
        else:
            lookup = {}
            for index, label in enumerate(np.asarray(classes).tolist()):
                lookup.setdefault(label, index)
            try:
                indexes = np.fromiter((lookup[label] for label in y.tolist()), dtype=int, count=len(y))
            except KeyError:
                unknown = sorted({str(label) for label in y.tolist() if label not in lookup})
                raise ValueError(f'Labels {unknown} are not among the classes {list(classes)}.') from None
        return np.asarray(X), np.asarray(indexes)


    def _fit_mixture_indexes(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fits ``mixture_`` on samples whose labels are consequent indexes."""
        mixture = rule_mixture.RuleMixture(C=self.mixture_C, non_negative=self.mixture_non_negative)
        self.mixture_ = mixture.fit(
            rule_mixture.rule_firing(self.rule_base, X), y, len(self.rule_base.get_rulebases()),
            keys=rule_mixture.antecedent_keys(self.rule_base), identities=rule_mixture.rule_keys(self.rule_base))


    def _fitted_mixture(self) -> rule_mixture.RuleMixture:
        """The fitted mixture, checked against the current rules."""
        mixture = getattr(self, 'mixture_', None)
        if mixture is None:
            raise ValueError("inference='mixture' needs fitted weights: call fit or fit_mixture.")
        if mixture.rule_keys_ is not None and mixture.rule_keys_ != rule_mixture.rule_keys(self.rule_base):
            raise ValueError('The rules changed after the mixture weights were fitted; call fit_mixture again.')
        return mixture


    def _mixture_firing(self, X: np.array) -> np.ndarray:
        try:
            X = X.values  # If X was a pandas dataframe
        except AttributeError:
            pass
        _check_no_missing(X)
        return rule_mixture.rule_firing(self.rule_base, np.asarray(X))


    def mixture_scores(self, X: np.array) -> np.array:
        """
        The mixture score of every class, ``b_c + sum_r W[r, c] * firing_r`` (``inference='mixture'``).

        Args:
            X: np array samples x features.

        Returns:
            np array samples x classes, in consequent order.
        """
        return self._fitted_mixture().scores(self._mixture_firing(X))


    def mixture_contributions(self, X: np.array) -> np.array:
        """
        What each rule adds to each class score, ``W[r, c] * firing_r`` (``inference='mixture'``).

        The contributions of a sample add up, over the rules, to its scores minus the biases. Rules are in
        ``rule_base.get_rules()`` order and classes in consequent order.

        Args:
            X: np array samples x features.

        Returns:
            np array samples x rules x classes.
        """
        return self._fitted_mixture().contributions(self._mixture_firing(X))


    def print_mixture(self, return_text: bool = False, decimals: int = 2):
        """
        Prints the rules with their mixture weight for every class, their strongest class and the biases.

        Args:
            return_text: if True, the text is returned instead of printed.
            decimals: decimals of the weights.
        """
        text = self._fitted_mixture().describe(self.rule_base, decimals=decimals)
        if return_text:
            return text
        print(text)


    def print_rules(self, return_rules:bool=False, bootstrap_results:bool=False) -> None:
        """
        Print the rules contained in the fitted rulebase.
        """
        return self.rule_base.print_rules(return_rules, bootstrap_results)


    def plot_fuzzy_variables(self) -> None:
        """
        Plot the fuzzy partitions in each fuzzy variable.
        """
        fuzzy_variables = self.rule_base.rule_bases[0].antecedents

        for ix, fv in enumerate(fuzzy_variables):
            vis_rules.plot_fuzzy_variable(fv)


    def rename_fuzzy_variables(self) -> None:
        """
        Renames the linguist labels so that high, low and so on are consistent. It does so usually after an optimization process.

        Returns:
            None. Names are sorted accorded to the central point of the fuzzy memberships.
        """

        for ix in range(len(self.rule_base)):
            fuzzy_variables = self.rule_base.rule_bases[ix].antecedents
            for jx, fv in enumerate(fuzzy_variables):
                if fv[0].shape() != 'categorical':
                    new_order_values = []
                    possible_names = FitRuleBase.vl_names[self.n_linguist_variables[jx]]

                    for zx, fuzzy_set in enumerate(fv.linguistic_variables):
                        studied_fz = fuzzy_set.type()
                        
                        if studied_fz == fs.FUZZY_SETS.t1:
                            f1 = np.mean(
                                fuzzy_set.membership_parameters[0] + fuzzy_set.membership_parameters[1])
                        elif (studied_fz == fs.FUZZY_SETS.t2):
                            f1 = np.mean(
                                fuzzy_set.secondMF_upper[0] + fuzzy_set.secondMF_upper[1])
                        elif studied_fz == fs.FUZZY_SETS.gt2:  # pragma: no branch - supported types are exhaustive
                            sec_memberships = fuzzy_set.secondary_memberships.values()
                            f1 = float(list(fuzzy_set.secondary_memberships.keys())[np.argmax(
                                [fzm.membership_parameters[2] for ix, fzm in enumerate(sec_memberships)])])

                        new_order_values.append(f1)

                    new_order = np.argsort(np.array(new_order_values))
                    fuzzy_sets_vl = fv.linguistic_variables

                    for jx, x in enumerate(new_order):
                        fuzzy_sets_vl[x].name = possible_names[jx]


    def get_rulebase(self) -> list[np.array]:
        """
        Get the rulebase obtained after fitting the classifier to the data.

        Returns:
            a matrix format for the rulebase.
        """
        return self.rule_base.get_rulebase_matrix()
    

    def reparametrize_loss(self, alpha:float, beta:float) -> None:
        """
        Changes the parameters in the loss function.

        The genetic search maximizes the macro F1 of the pruned rule base on the training data minus two
        penalties: ``beta`` times the share of classes left without rules, and ``alpha`` times the share of
        the possible antecedent conditions (``nRules * nAnts``) the rule base uses. Keep both weights small
        so that they only decide between rule bases of similar macro F1.

        Args:
            alpha: weight of the compactness penalty. Default ``DEFAULT_COMPACTNESS_WEIGHT``.
            beta: weight of the class-coverage penalty. Default ``DEFAULT_COVERAGE_WEIGHT``.

        Note:
            Does not check for convexity preservation. The user can play with these parameters as it wills.
        """
        self.alpha_ = alpha
        self.beta_ = beta


    def reparametrice_loss(self, alpha: float, beta: float) -> None:
        """
        Deprecated spelling of reparametrize_loss.
        """
        warnings.warn('reparametrice_loss is deprecated; use reparametrize_loss.', DeprecationWarning, stacklevel=2)
        self.reparametrize_loss(alpha, beta)


    def __call__(self, X:np.array) -> np.array:
        """
        Returns the predicted class for each sample.

        Args:
            X: np array samples x features.

        Returns:
            np array samples (x 1) with the predicted class.
        """
        return self.predict(X)


class FitRuleBase(Problem):
    """
    Class to model, independently of the optimizer, the fitting of a rulebase for a classification problem using Evolutionary strategies.
    Supports type 1 and iv fs (iv-type 2)
    """

    #: 'dense' or 'sparse': how candidates are decoded (set by the constructor from its ``rule_format``).
    rule_format = 'dense'

    def _init_optimize_vl(self, fuzzy_type: fs.FUZZY_SETS, n_linguist_variables: int, domain: list[(float, float)] = None, categorical_variables: list[int] = None, X=None,
                          ordinal_conditions=False, compound_terms=None):
        """
        Inits the corresponding fields if no linguistic partitions were given.

        Args:
            fuzzy_type: FUZZY_SET enum type in fuzzy_sets module. The kind of fuzzy set used.
            n_linguistic_variables: number of linguistic variables per antecedent.
            domain: list of the limits for each variable. If None (default) the classifier will compute them empirically.
            ordinal_conditions: True for ``at least`` / ``at most`` conditions on every numerical variable, or a
                collection of features (names or indexes) for those only.
            compound_terms: mapping from a feature to its named compound terms, or None.
        """
        from . import utils

        self.lvs = None
        self.vl_names = [FitRuleBase.vl_names[n_vars] if n_vars < len(FitRuleBase.vl_names) else [str(ix) for ix in range(n_vars)] for n_vars in n_linguist_variables]
        

        self.fuzzy_type = fuzzy_type
        self.domain = domain
        self._precomputed_truth = None
        self.categorical_mask = categorical_variables
        self.categorical_boolean_mask =  np.array(categorical_variables) > 0 if categorical_variables is not None else None 
        self.categorical_variables = {}
        for ix, cat in enumerate(categorical_variables):
            if cat > 0:
                self.categorical_variables[ix] = utils.construct_crisp_categorical_partition(np.array(X)[:, ix], self.var_names[ix], fuzzy_type)
        
        self.n_lv_possible = []
        for ix in range(len(self.categorical_mask)):
            if self.categorical_mask[ix] > 0:
                self.n_lv_possible.append(len(self.categorical_variables[ix]))
            else:
                self.n_lv_possible.append(n_linguist_variables[ix])

        # Term codes a gene can select per variable: the terms, and with ordinal conditions the extra
        # ``at least`` / ``at most`` ones of the numerical variables (categories are not ordered).
        fs.check_condition_options(ordinal_conditions, compound_terms)
        if isinstance(ordinal_conditions, (bool, np.bool_)) or ordinal_conditions is None:
            everywhere, chosen = bool(ordinal_conditions), set()
        else:
            everywhere, chosen = False, fs.resolve_features(ordinal_conditions, [self.var_names], 'ordinal_conditions')
        self.ordinal_variables = []
        for ix, n_terms in enumerate(self.n_lv_possible):
            eligible = self.categorical_mask[ix] <= 0 and n_terms >= 3
            if ix in chosen and not eligible:
                raise ValueError(f'ordinal_conditions: variable {self.var_names[ix]!r} cannot offer at least / at most '
                                 'conditions (it needs 3 or more terms that are not categorical).')
            self.ordinal_variables.append(bool((everywhere or ix in chosen) and eligible))
        self.compound_variables = {}
        for key, entries in (compound_terms or {}).items():
            ix = fs._resolve_feature(key, [self.var_names], 'compound_terms')
            if ix in self.compound_variables:
                raise ValueError(f'compound_terms: feature {self.var_names[ix]!r} is given twice.')
            if self.categorical_mask[ix] > 0:
                term_names = [term.name for term in self.categorical_variables[ix]]
            else:
                term_names = list(self.vl_names[ix])
            ordinal_sets = fs._ordinal_sets(term_names) if self.ordinal_variables[ix] else {}
            self.compound_variables[ix] = fs.resolve_compound_entries(entries, term_names, self.var_names[ix], ordinal_sets)
            if self.categorical_mask[ix] > 0:  # the decoded categorical variable is built once
                self.categorical_variables[ix] = fs.enable_conditions(
                    [self.categorical_variables[ix]], False, {0: [(name, list(sets)) for name, sets in self.compound_variables[ix]]})[0]
        self.n_term_codes = [(fs.ordinal_alphabet_size(n) if ordinal else n) + len(self.compound_variables.get(ix, ()))
                             for ix, (n, ordinal) in enumerate(zip(self.n_lv_possible, self.ordinal_variables))]


    def _init_precomputed_vl(self, linguist_variables: list[fs.fuzzyVariable], X: np.array, ordinal_conditions=False,
                             compound_terms=None):
        """
        Inits the corresponding fields if linguistic partitions for each variable are given.

        Args:
            linguistic_variables: list of fuzzyVariables type.
            X: np array samples x features.
            ordinal_conditions: True, or a collection of features, if the search works on copies of the variables
                that offer ``at least`` / ``at most`` conditions (the given variables are not changed).
            compound_terms: mapping from a feature to named compound terms the copies also offer, or None.
        """
        if fs.conditions_requested(ordinal_conditions, compound_terms):
            self.lvs = fs.enable_conditions(linguist_variables, ordinal_conditions, compound_terms, names=[self.var_names])
        else:
            self.lvs = linguist_variables
        self.vl_names = [lv.linguistic_variable_names() for lv in self.lvs]
        self.n_lv_possible = [len(lv.linguistic_variable_names()) for lv in self.lvs]
        self.n_term_codes = [fs.condition_count(lv) for lv in self.lvs]
        self.fuzzy_type = self.lvs[0].fs_type
        self.domain = None
        self._precomputed_truth = rules.compute_antecedents_memberships(self.lvs, X)

    vl_names = [  # Linguistic variable names prenamed for some specific cases.
        [],
        [],
        ['Low', 'High'],
        ['Low', 'Medium', 'High'],
        ['Low', 'Medium', 'High', 'Very High'],
        ['Very Low', 'Low', 'Medium', 'High', 'Very High']
    ]

    def __init__(self, X: np.array, y: np.array, nRules: int, nAnts: int, n_classes: int, thread_runner: Optional[Any]=None,
                 linguistic_variables:list[fs.fuzzyVariable]=None, n_linguistic_variables:int=3, fuzzy_type=fs.FUZZY_SETS.t1, domain:list=None, categorical_mask: np.array=None,
                 tolerance:float=0.01, alpha:float=DEFAULT_COMPACTNESS_WEIGHT, beta:float=DEFAULT_COVERAGE_WEIGHT, ds_mode: int =0, allow_unknown:bool=False, backend_name:str='pymoo', var_names:list=None, pareto: bool = False,
                 batch_size: Optional[int] = None, ordinal_conditions=False, compound_terms: Optional[dict] = None,
                 rule_format: str = 'auto') -> None:
        """
        Cosntructor method. Initializes the classifier with the number of antecedents, linguist variables and the kind of fuzzy set desired.

        Args:
            X: np array or pandas dataframe samples x features.
            y: np vector containing the target classes. vector sample
            nRules: number of rules to optimize.
            nAnts: max number of antecedents to use.
            n_class: number of classes in the problem. If None (as default) it will be computed from the data.
            linguistic_variables: list of linguistic variables precomputed. If given, the rest of conflicting arguments are ignored.
            n_linguistic_variables: number of linguistic variables per antecedent.
            fuzzy_type: Define the fuzzy set or fuzzy set extension used as linguistic variable.
            domain: list with the upper and lower domains of each input variable. If None (as default) it will stablish the empirical min/max as the limits.
            tolerance: float. Tolerance for the size evaluation.
            alpha: float. Weight of the compactness penalty in the fitness function (see ``BaseFuzzyRulesClassifier.reparametrize_loss``).
            beta: float. Weight of the class-coverage penalty in the fitness function.
            ds_mode: int. Mode for the dominance score. 0: normal dominance score, 1: rules without weights, 2: weights optimized for each rule based on the data.
            allow_unknown: if True, a sample that fires no rule is predicted as the unknown class (-1); if False, as the most frequent class of y.
            var_names: list of variable names. If None, extracted from DataFrame columns or auto-generated.
            pareto: if True, the problem has two objectives for a Pareto search: one minus the macro F1 with
                the class-coverage penalty, and the share of the possible conditions used. ``alpha`` is unused.
            batch_size: None (default) to compute each candidate's firing strengths for all the samples at once, or
                a number of samples to compute them for at a time. Every candidate is still scored on all the
                samples and gets the same score; only memory and time change. Type-1 and interval Type-2 sets.
            ordinal_conditions: if True, a rule may also say ``x IS at least t`` or ``x IS at most t`` for the
                terms ``t`` of a numerical variable other than its lowest and highest, besides a single term. The
                term gene then selects among more options (see ``n_term_codes``); categorical variables keep
                single terms. Type-1 and interval Type-2 sets. Off by default: the encoding is unchanged. A collection
                of features (names or indexes) restricts the conditions to those variables.
            compound_terms: mapping from a feature (name or index) to ``[(name, [terms])...]``: named conditions
                whose membership is the bounded sum of the listed terms, coded after the terms and the ordinal
                conditions (see ``BaseFuzzyRulesClassifier``).
            rule_format: 'dense', 'sparse' or 'auto' (``rules.resolve_rule_format`` for ``nRules`` rules over the
                features of ``X``), kept resolved in ``rule_format``. Sparse candidates are decoded into
                ``rules.SparseRule`` objects and, in the array evaluation, into their conditions alone, so no
                structure grows with rules x features. The scores are the same.
        """
        if var_names is not None:
            self.var_names = var_names
            self.X = np.array(X) if not isinstance(X, np.ndarray) else X
        else:
            try:
                self.var_names = list(X.columns)
                self.X = X.values
            except AttributeError:
                self.X = X
                self.var_names = [str(ix) for ix in range(X.shape[1])]

        self.tolerance = tolerance
        self.y = y
        self.classes_names = np.unique(y)
        self.nRules = nRules
        self.nAnts = nAnts
        self.rule_format = rules.resolve_rule_format(rule_format, nRules, self.X.shape[1])
        self.nCons = 1  # This is fixed to MISO rules.
        self.ds_mode = rules.resolve_ds_mode(ds_mode)
        self.allow_unknown = allow_unknown

        if n_classes is not None:
            self.n_classes = n_classes
        else:
            self.n_classes = len(np.unique(y))
        # Every decoded rule base falls back to these when no rule fires, as the objective does.
        self._class_priors = _class_priors(np.asarray(y), self.n_classes)

        if categorical_mask is None:
            self.categorical_mask = np.zeros(X.shape[1])
            categorical_mask = self.categorical_mask

        if linguistic_variables is not None:
            self._init_precomputed_vl(linguistic_variables, X, ordinal_conditions, compound_terms)
        else:
            if isinstance(n_linguistic_variables, int):
                n_linguistic_variables = [n_linguistic_variables] * self.X.shape[1]
            self._init_optimize_vl(
                fuzzy_type=fuzzy_type, n_linguist_variables=n_linguistic_variables, categorical_variables=categorical_mask, domain=domain, X=X,
                ordinal_conditions=ordinal_conditions, compound_terms=compound_terms)

        self.batch_size = batch_size
        if batch_size is not None:
            self._check_batch_size(batch_size)

        possible_antecedent_bounds = np.array(
            [[0, self.X.shape[1] - 1]] * self.nAnts * self.nRules)  
        # A term gene does not know which feature its slot will hold (that is the
        # gene next to it), so every slot is bounded by the largest partition and
        # the decoders map the gene proportionally onto the feature's own terms:
        # term = (gene * n_terms) // max_terms, see ``_fitness.remap_term``.
        # Clipping to the last term instead would make the last term of every
        # smaller variable more likely under uniform sampling. Bounding slot j by
        # feature j's count would stop later, larger variables from ever using
        # their extra terms. Equal term counts give the same bounds and the same
        # decoding as before. With ordinal conditions the gene selects among
        # ``n_term_codes`` (terms, then ``at least`` / ``at most`` conditions) in
        # the same way; without them the codes are the terms.
        max_terms = max(self.n_term_codes)
        vl_antecedent_bounds = np.array(
            [[-1, max_terms - 1] for ax in range(self.nAnts)] * self.nRules) # -1 means not caring
        antecedent_bounds = np.concatenate(
            (possible_antecedent_bounds, vl_antecedent_bounds))
        vars_antecedent = {ix: Integer(
            bounds=antecedent_bounds[ix]) for ix in range(len(antecedent_bounds))}
        aux_counter = len(vars_antecedent)

        if self.lvs is None:
            self.feature_domain_bounds = np.array(
                [[0, 99] for ix in range(self.X.shape[1])])
            if self.fuzzy_type not in (fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2):
                raise ValueError(f"Fuzzy type {self.fuzzy_type} not supported for dynamic membership optimization. "
                               "Please provide precomputed linguistic_variables.")
            correct_size = [_partition_genes(n_terms, self.fuzzy_type) for n_terms in self.n_lv_possible]
            membership_bounds = np.concatenate(
                [[self.feature_domain_bounds[ixx]] * correct_size[ixx] for ixx in range(len(self.n_lv_possible))])
            
            vars_memberships = {
                aux_counter + ix: Integer(bounds=membership_bounds[ix]) for ix in range(len(membership_bounds))}
            aux_counter += len(vars_memberships)

        final_consequent_bounds = np.array(
            [[-1, self.n_classes - 1]] * self.nRules)
        vars_consequent = {aux_counter + ix: Integer(
            bounds=final_consequent_bounds[ix]) for ix in range(len(final_consequent_bounds))}

        if self.lvs is None:
            vars = {key: val for d in [
                vars_antecedent, vars_memberships, vars_consequent] for key, val in d.items()}
            varbound = np.concatenate(
                (antecedent_bounds, membership_bounds, final_consequent_bounds), axis=0)
        else:
            vars = {key: val for d in [vars_antecedent,
                                       vars_consequent] for key, val in d.items()}
            varbound = np.concatenate(
                (antecedent_bounds, final_consequent_bounds), axis=0)
        
        if self.ds_mode == 2:
            weights_bounds = np.array([[0, 99] for ix in range(self.nRules)])

            vars_weights = {max(vars.keys()) + 1 + ix: Integer(
                bounds=weights_bounds[ix]) for ix in range(len(weights_bounds))}
            vars = {key: val for d in [vars, vars_weights] for key, val in d.items()}
            varbound = np.concatenate((varbound, weights_bounds), axis=0)

        nVar = len(varbound)
        self.single_gen_size = nVar
        self.alpha_ = alpha
        self.beta_ = beta
        # A rule has at most one condition per selected variable.
        self._max_conditions = self.nRules * min(self.nAnts, self.X.shape[1])
        self.pareto = pareto
        self.backend_name = backend_name

        if self.lvs is None:
            self._normalization_domain()

        if thread_runner is not None:
            self._external_elementwise_runner = True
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
            self._external_elementwise_runner = False
            super().__init__(
                vars=vars,
                n_var=nVar,
                n_obj=2 if pareto else 1,
                elementwise=True,
                vtype=int,
                xl=varbound[:, 0],
                xu=varbound[:, 1])


    def _normalization_domain(self) -> tuple:
        """
        Return fit-local empirical bounds for chromosome normalization.

        These deliberately use the decoder's nan-aware empirical bounds, not
        the user-supplied sampling domain. A new problem is created on refit.
        """
        if not hasattr(self, '_normalization_domain_cache'):
            minimum = np.zeros(self.X.shape[1])
            maximum = np.zeros(self.X.shape[1])
            for ix in range(self.X.shape[1]):
                column = self.X[:, ix]
                # A numerical column keeps its numbers even inside an object
                # array (a mixed DataFrame): only categorical columns count
                # their categories.
                mask = getattr(self, 'categorical_mask', None)
                categorical = mask is not None and mask[ix] > 0
                numeric = None
                if not categorical:
                    try:
                        numeric = column.astype(float)
                    except (TypeError, ValueError):
                        numeric = None
                if numeric is not None:
                    minimum[ix] = np.nanmin(numeric)
                    maximum[ix] = np.nanmax(numeric)
                else:
                    maximum[ix] = len(np.unique(column[~pd.isna(column)]))
            span = maximum - minimum
            for values in (minimum, maximum, span):
                values.flags.writeable = False
            self._normalization_domain_cache = minimum, maximum, span
        return self._normalization_domain_cache


    def _decode_t1_terms(self, x: np.array, pointer: int, n_terms: int) -> list:
        """
        The raw trapezoids of one Type-1 variable of ``n_terms`` terms whose genes start at ``pointer``: one array
        ``[a, b, c, d]`` per term. Neighbouring trapezoids share their borders, so the first term takes 4 genes,
        the last one 3 and each of the others 4, as ``_partition_genes`` counts, and every parameter is the
        running sum of the genes before it.
        """
        lv_FS = []
        for lx in range(n_terms):
            parameter_pointer = pointer
            if lx == 0:
                fz_parameters_idx0 = x[parameter_pointer]
                fz_parameters_idx1 = x[parameter_pointer + 1]
                fz_parameters_idx2 = x[parameter_pointer + 2]
                fz_parameters_idx3 = x[parameter_pointer + 3]

                fz0 = fz_parameters_idx0
                fz1 = fz_parameters_idx0
                fz2 = fz1 + fz_parameters_idx1
                next_fz0 = fz2 + fz_parameters_idx2
                fz3 = next_fz0 + fz_parameters_idx3

                fz_parameters = np.array([fz0, fz1, fz2, fz3])
                pointer += 4

            elif lx == n_terms - 1:
                fz_parameters_idx1 = x[parameter_pointer]
                fz_parameters_idx2 = x[parameter_pointer + 1]

                fz0 = next_fz0
                fz1 = fz3 + fz_parameters_idx1
                fz2 = fz1 + fz_parameters_idx2
                fz3 = fz2

                fz_parameters = np.array([fz0, fz1, fz2, fz3])
                pointer += 3
            else:
                fz_parameters_idx1 = x[parameter_pointer]
                fz_parameters_idx2 = x[parameter_pointer + 1]
                fz_parameters_idx3 = x[parameter_pointer + 2]
                fz_parameters_idx4 = x[parameter_pointer + 3]

                fz0 = next_fz0
                fz1 = fz3 + fz_parameters_idx1
                fz2 = fz1 + fz_parameters_idx2
                next_fz0 = fz2 + fz_parameters_idx3
                fz3 = next_fz0 + fz_parameters_idx4
                pointer += 4
                
                fz_parameters = np.array([fz0, fz1, fz2, fz3])

            lv_FS.append(fz_parameters)
        return lv_FS


    def _decode_t2_terms(self, x: np.array, pointer: int, n_terms: int) -> list:
        """
        The raw interval trapezoids of one Type-2 variable of ``n_terms`` terms whose genes start at ``pointer``:
        a pair ``(lower, upper)`` of arrays ``[a, b, c, d]`` per term (6 genes for the first and each middle term,
        2 for the last).
        """
        lv_FS = []
        for lx in range(n_terms):
            parameter_pointer = pointer
            if lx == 0:
                fz_parameters_idx0 = x[parameter_pointer]
                fz_parameters_idx1 = x[parameter_pointer + 1]
                fz_parameters_idx2 = x[parameter_pointer + 2]
                fz_parameters_idx3 = x[parameter_pointer + 3]
                fz_parameters_idx4 = x[parameter_pointer + 4]
                fz_parameters_idx5 = x[parameter_pointer + 5]
                
                l_fz0 = fz_parameters_idx0
                l_fz1 = l_fz0
                l_fz2 = l_fz1 + fz_parameters_idx1
                next_ufz0 = l_fz2 + fz_parameters_idx2
                next_lfz0 = next_ufz0 + fz_parameters_idx3
                l_fz3 = next_lfz0 + fz_parameters_idx4

                u_fz0 = l_fz0
                u_fz1 = u_fz0
                u_fz2 = l_fz2
                u_fz3 = l_fz3 + fz_parameters_idx5

                l_fz_parameters = np.array([l_fz0, l_fz1, l_fz2, l_fz3])
                u_fz_parameters = np.array([u_fz0, u_fz1, u_fz2, u_fz3])
                next_init = l_fz2 + fz_parameters_idx4
                pointer += 6
                
            elif lx == n_terms - 1:
                fz_parameters_idx0 = x[parameter_pointer]
                fz_parameters_idx1 = x[parameter_pointer + 1]
                
                u_fz0 = next_ufz0
                l_fz0 = next_lfz0
                u_fz1 = u_fz3 + fz_parameters_idx0
                l_fz1 = u_fz1
                u_fz2 = l_fz1 + fz_parameters_idx1
                l_fz2 = u_fz2
                l_fz3 = l_fz2
                u_fz3 = l_fz3

                l_fz_parameters = np.array([l_fz0, l_fz1, l_fz2, l_fz3])
                u_fz_parameters = np.array([u_fz0, u_fz1, u_fz2, u_fz3])
                pointer += 2
                
            else:
                fz_parameters_idx0 = x[parameter_pointer]
                fz_parameters_idx1 = x[parameter_pointer + 1]
                fz_parameters_idx2 = x[parameter_pointer + 2]
                fz_parameters_idx3 = x[parameter_pointer + 3]
                fz_parameters_idx4 = x[parameter_pointer + 4]
                fz_parameters_idx5 = x[parameter_pointer + 5]

                u_fz0 = next_ufz0
                l_fz0 = next_lfz0

                l_fz1 = u_fz3 + fz_parameters_idx0
                u_fz1 = l_fz1
                l_fz2 = l_fz1 + fz_parameters_idx1
                u_fz2 = l_fz2

                next_ufz0 = l_fz2 + fz_parameters_idx2
                next_lfz0 = next_ufz0 + fz_parameters_idx3

                l_fz3 = next_lfz0 + fz_parameters_idx4
                u_fz3 = l_fz3 + fz_parameters_idx5

                l_fz_parameters = np.array([l_fz0, l_fz1, l_fz2, l_fz3])
                u_fz_parameters = np.array([u_fz0, u_fz1, u_fz2, u_fz3])
                pointer += 6

            lv_FS.append((l_fz_parameters, u_fz_parameters))
        return lv_FS


    def _decode_membership_functions(self, x: np.array, fuzzy_type: fs.FUZZY_SETS,
                                     used: Optional[np.ndarray] = None) -> list[fs.fuzzyVariable]:
        """
        Decode membership function parameters from gene encoding.

        Args:
            x: gene array containing encoded membership function parameters
            fuzzy_type: type of fuzzy set (t1 or t2)
            used: optional boolean mask of the features whose partitions are needed; the others are None in the
                result. A variable is decoded from its own genes alone, so the ones built are unchanged.

        Returns:
            list of fuzzyVariable objects with decoded membership functions
        """
        third_pointer = 2 * self.nAnts * self.nRules
        aux_pointer = 0
        antecedents = []

        for fuzzy_variable in range(self.X.shape[1]):
            linguistic_variables = []

            # Each variable takes exactly the genes the chromosome holds for it. Decoding a variable with a single
            # term (a constant column, which becomes a one-category categorical variable) reads more genes than
            # that (4 instead of 3 for T1, 6 instead of 2 for T2); advancing by what was read shifted every later
            # variable onto the wrong genes, up to the consequents or past the chromosome's end.
            variable_start = aux_pointer
            variable_genes = _partition_genes(self.n_lv_possible[fuzzy_variable], fuzzy_type)
            if used is not None and not used[fuzzy_variable]:
                # No rule reads it: its genes are skipped, by the width the chromosome reserves for them.
                aux_pointer = variable_start + variable_genes
                antecedents.append(None)
                continue
            if self.categorical_boolean_mask is not None and self.categorical_boolean_mask[fuzzy_variable]:
                # A categorical variable keeps its crisp partition, so its genes are skipped.
                aux_pointer = variable_start + variable_genes
                antecedents.append(self.categorical_variables[fuzzy_variable])
                continue

            terms = self._decode_t1_terms if fuzzy_type == fs.FUZZY_SETS.t1 else self._decode_t2_terms
            lv_FS = terms(x, third_pointer + variable_start, self.n_lv_possible[fuzzy_variable])
            aux_pointer = variable_start + variable_genes

            # Build fuzzy variable from the decoded parameters
            for lx, relevant_lv in enumerate(lv_FS):
                if fuzzy_type == fs.FUZZY_SETS.t1:
                    proper_FS = fs.FS(self.vl_names[fuzzy_variable][lx], relevant_lv, None)
                elif fuzzy_type == fs.FUZZY_SETS.t2:  # pragma: no branch - lv_FS contains only decoded T1/T2 sets
                    proper_FS = fs.IVFS(self.vl_names[fuzzy_variable][lx], relevant_lv[0], relevant_lv[1], None)
                linguistic_variables.append(proper_FS)

            linguistic_variable = fs.fuzzyVariable(self.var_names[fuzzy_variable], linguistic_variables)

            antecedents.append(linguistic_variable)
        
        return antecedents


    def encode_rulebase(self, rule_base: rules.MasterRuleBase, optimize_lv: bool) -> np.array:
        """
        Given a rule base, constructs the corresponding gene associated with that rule base.

        GENE STRUCTURE

        First: antecedents chosen by each rule. Size: nAnts * nRules (index of the antecedent)
        Second: Variable linguistics used. Size: nAnts * nRules
        Third: Parameters for the fuzzy partitions of the chosen variables. Size: nAnts * self.n_linguistic_variables * 8|4 (2 trapezoidal memberships if t2)
        Four: Consequent classes. Size: nRules

        Args:
            rule_base: rule base object.
            optimize_lv: must be False: only genes over fixed linguistic variables can be encoded.

        Returns:
            np array of size self.single_gen_size.

        Raises:
            NotImplementedError: if optimize_lv is True.
            ValueError: if the problem does not have one antecedent slot per feature.
        """
        if optimize_lv:
            raise NotImplementedError('Encoding optimized membership functions is not supported. '
                                      'Encode rule bases over fixed linguistic variables instead.')
        if self.nAnts != self.X.shape[1]:
            raise ValueError('Encoding a rule base needs one antecedent slot per feature (nAnts equal to the number of features).')

        gene = np.zeros((self.single_gen_size,))
        max_terms = max(self.n_term_codes)
        rule_consequents = rule_base.get_consequents()
        nreal_rules = len(rule_consequents)

        # Pointer to the fourth section of the gene: consequents
        fourth_pointer = 2 * self.nAnts * self.nRules

        # Pointer to the fifth section of the gene: weights, which the decoder divides by 100
        fifth_pointer = fourth_pointer + self.nRules
        if self.ds_mode == 2:
            for ix, rule in enumerate(rule_base.get_rules()):
                gene[fifth_pointer + ix] = min(round(getattr(rule, 'weight', 1.0) * 100), 99)

        # First and second sections of the gene: antecedents and linguistic variables
        for i0, rule in enumerate(rule_base.get_rules()):  # Reconstruct the rules
            first_pointer = i0 * self.nAnts
            second_pointer = (self.nRules * self.nAnts) + i0 * self.nAnts

            for ax, linguistic_variable in enumerate(rule.antecedents):
                gene[first_pointer + ax] = ax
                # Inverse of the decoder's proportional term map.
                gene[second_pointer + ax] = term_gene(linguistic_variable, self.n_term_codes[ax], max_terms)

            # Update the fourth section of the gene: consequents using the fourth pointer
            gene[fourth_pointer + i0] = rule_consequents[i0]

        # Fill the rest of the rules with don't care values and no consequent
        for vx in range(nreal_rules, self.nRules):
            first_pointer = vx * self.nAnts
            second_pointer = (self.nRules * self.nAnts) + vx * self.nAnts

            for ax in range(self.nAnts):
                gene[first_pointer + ax] = ax
                gene[second_pointer + ax] = -1

            gene[fourth_pointer + vx] = -1

        return np.array(list(map(int, gene)))
        


    def _consequent_pointer(self, fuzzy_type: fs.FUZZY_SETS) -> int:
        """
        Returns the gene offset at which the consequent classes start.

        Args:
            fuzzy_type: a enum type. Check fuzzy_sets for complete specification.

        Returns:
            int. Index of the first consequent gene.
        """
        if self.lvs is not None:
            # If no memberships are optimized.
            return 2 * self.nAnts * self.nRules

        # If memberships are optimized.
        mf_size = 4 if fuzzy_type == fs.FUZZY_SETS.t1 else 6
        if fuzzy_type == fs.FUZZY_SETS.t1:
            return 2 * self.nAnts * self.nRules + \
                len(self.n_lv_possible) * 3 + sum(np.array(self.n_lv_possible)-1) * 4 # 4 is the size of the membership function, 3 is the size of the first (and last) membership function
        else:  # Only Type-1 and Type-2 partitions are optimized.
            return 2 * self.nAnts * self.nRules + \
                len(self.n_lv_possible) * 2 + sum(np.array(self.n_lv_possible)-1) * mf_size


    def _normalized_t1_parameters(self, x: np.array, feature: int) -> list:
        """
        The trapezoids ``[a, b, c, d]`` (lists of floats, one per term) of the optimized Type-1 partition of a
        numeric feature, decoded from its own genes and mapped onto the feature's normalization domain.

        This is the one place the partition is normalized: the variable objects of ``_decode_antecedents`` are built
        from it, and so are the membership rows of the rule-major route, which needs no objects. The parameters of
        all the terms go through the same arithmetic at once (every operation is elementwise, so each value is the
        one computed on its term alone).
        """
        min_domain, max_domain, range_domain = self._normalization_domain()
        raw = np.array(self._decode_t1_terms(x, self._partition_gene_slices()[feature][0], self.n_lv_possible[feature]))
        min_lv = np.min(raw)
        max_lv = np.max(raw)
        return ((raw - min_lv) / (max_lv - min_lv) * range_domain[feature] + min_domain[feature]).tolist()

    def _decode_t1_parameters(self, x: np.array, used: np.ndarray) -> list:
        """
        The normalized trapezoids (see ``_normalized_t1_parameters``) of every numeric feature in the boolean mask
        ``used``, indexed by feature; None for the others. No variable object is built: the rule-major route reads
        the parameters alone.
        """
        slices = self._partition_gene_slices()
        parameters = [None] * len(slices)
        for feature in np.flatnonzero(used).tolist():
            if slices[feature] is not None:
                parameters[feature] = self._normalized_t1_parameters(x, feature)
        return parameters

    def _decode_antecedents(self, x: np.array, fuzzy_type: fs.FUZZY_SETS, used: Optional[np.ndarray] = None) -> list:
        """
        Decodes the fuzzy variables a subject uses as antecedents.

        Shared by the rule-object decoder and the array evaluation path so that
        partition normalization has a single implementation.

        Args:
            x: integer gene of a rulebase.
            fuzzy_type: enum type, see fuzzy_sets.
            used: optional boolean mask of the features whose optimized partitions are needed; the others are
                None in the result. Each partition is normalized on its own, so the ones built are unchanged.

        Returns:
            list of fuzzy variables.
        """
        if self.lvs is None:
            min_domain, max_domain, range_domain = self._normalization_domain()
            # Type-1 sets are built once, from the normalized parameters; the raw variables an interval set is
            # normalized from (its constructor checks them) are built as before.
            antecedents_raw = (None if fuzzy_type == fs.FUZZY_SETS.t1
                               else self._decode_membership_functions(x, fuzzy_type, used))

            # Normalize the membership functions to the data domain
            antecedents = []
            for fuzzy_variable in range(self.X.shape[1]):
                if used is not None and not used[fuzzy_variable]:
                    antecedents.append(None)
                elif self.categorical_boolean_mask is not None and self.categorical_boolean_mask[fuzzy_variable]:
                    antecedents.append(self.categorical_variables[fuzzy_variable])
                else:
                    # Extract raw parameters and normalize based on fuzzy type
                    if fuzzy_type == fs.FUZZY_SETS.t1:
                        domain = (min_domain[fuzzy_variable], max_domain[fuzzy_variable])
                        linguistic_variables = [
                            fs.FS(self.vl_names[fuzzy_variable][lx], parameters, domain)
                            for lx, parameters in enumerate(self._normalized_t1_parameters(x, fuzzy_variable))]
                    else:
                        fv_raw = antecedents_raw[fuzzy_variable]
                        # For T2/IVFS, extract both lower and upper parameters
                        lv_lower = [lv.secondMF_lower for lv in fv_raw.linguistic_variables]
                        lv_upper = [lv.secondMF_upper for lv in fv_raw.linguistic_variables]
                        all_params = lv_lower + lv_upper
                        min_lv = np.min(np.array(all_params))
                        max_lv = np.max(np.array(all_params))

                        linguistic_variables = []
                        for lx in range(len(lv_lower)):
                            lower = np.array(lv_lower[lx])
                            upper = np.array(lv_upper[lx])
                            lower = (lower - min_lv) / (max_lv - min_lv) * range_domain[fuzzy_variable] + min_domain[fuzzy_variable]
                            upper = (upper - min_lv) / (max_lv - min_lv) * range_domain[fuzzy_variable] + min_domain[fuzzy_variable]
                            proper_FS = fs.IVFS(self.vl_names[fuzzy_variable][lx], lower.tolist(), upper.tolist(), (min_domain[fuzzy_variable], max_domain[fuzzy_variable]))
                            linguistic_variables.append(proper_FS)

                    linguistic_variable = fs.fuzzyVariable(self.var_names[fuzzy_variable], linguistic_variables)
                    if self.ordinal_variables[fuzzy_variable]:
                        linguistic_variable.ordinal = True  # decoded partitions are sorted: no order check needed
                    if fuzzy_variable in self.compound_variables:
                        linguistic_variable.compound = self.compound_variables[fuzzy_variable]
                    antecedents.append(linguistic_variable)
                             
        else:
            antecedents = self.lvs

        return antecedents


    def _construct_ruleBase(self, x: np.array, fuzzy_type: fs.FUZZY_SETS) -> rules.MasterRuleBase:
        """
        Given a subject, it creates a rulebase according to its specification.

        Args:
            x: gen of a rulebase. type: dict.
            fuzzy_type: a enum type. Check fuzzy_sets for complete specification (two fields, t1 and t2, to mark which fs you want to use)

        Returns:
            a rulebase object.
        """

        rule_list = [[] for _ in range(self.n_classes)]

        '''
        GEN STRUCTURE

        First: features chosen by each rule. Size: nAnts * nRules
        Second: linguistic labels used. Size: nAnts * nRules
        Third: Parameters for the fuzzy partitions of the chosen variables. Size: X.shape[1] * ((self.n_linguistic_variables-1) * mf_size + 2)
        Four: Consequent classes. Size: nRules
        Five: Weights for each rule. Size: nRules (only if ds_mode == 2)
        Sixth: Modifiers for the membership functions. Size: len(self.lvs) * nAnts * nRules
        '''
        fourth_pointer = self._consequent_pointer(fuzzy_type)

        if self.ds_mode == 2:
            fifth_pointer = fourth_pointer + self.nRules
        else:
            fifth_pointer = fourth_pointer

        if self.ds_mode == 2:
            sixth_pointer = fifth_pointer + self.nRules
        else:
            sixth_pointer = fifth_pointer
        
        aux_pointer = 0

        # Integer sampling doesnt work fine in pymoo, so we do this (which is btw what pymoo is really doing if you just set integer optimization)
        try:
            # subject might come as a dict.
            x = np.array(list(x.values())).astype(int)
        except AttributeError:
            x = x.astype(int)

        max_terms = max(self.n_term_codes)
        sparse = self.rule_format == 'sparse'
        for i0 in range(self.nRules):  # Reconstruct the rules
            first_pointer = i0 * self.nAnts
            chosen_ants = x[first_pointer:first_pointer + self.nAnts]

            second_pointer = (i0 * self.nAnts) + (self.nAnts * self.nRules)
            # Shape: self.nAnts + self.n_lv_possible  + 1
            antecedent_parameters = x[second_pointer:second_pointer+self.nAnts]

            if sparse:
                # The same rule as the dense branch, without its feature-long array: slots are written left to
                # right, so a feature chosen twice keeps its last slot, and -1 leaves it a don't-care.
                conditions = {}
                for jx, ant in enumerate(chosen_ants):
                    conditions[int(ant)] = int(remap_term(antecedent_parameters[jx], self.n_term_codes[ant],
                                                          max_terms))
                conditions = {feature: code for feature, code in conditions.items() if code != -1}
                has_conditions = bool(conditions)
            else:
                init_rule_antecedents = np.zeros(
                    (self.X.shape[1],)) - 1  # -1 is dont care
                for jx, ant in enumerate(chosen_ants):
                    antecedent_parameters[jx] = remap_term(antecedent_parameters[jx], self.n_term_codes[ant], max_terms)

                    init_rule_antecedents[ant] = antecedent_parameters[jx]
                has_conditions = np.any(init_rule_antecedents != -1)

            consequent_idx = x[fourth_pointer + aux_pointer]

            assert consequent_idx < self.n_classes, "Consequent class is not valid. Something in the gene is wrong."
            aux_pointer += 1
 
            if self.ds_mode == 2:
                rule_weight = x[fifth_pointer + i0] / 100
            else:
                rule_weight = 1.0

            if consequent_idx != -1 and has_conditions:
                if sparse:
                    rs_instance = rules.SparseRule(conditions, 0, None, n_features=self.X.shape[1])
                else:
                    rs_instance = rules.RuleSimple(init_rule_antecedents, 0, None)
                if self.ds_mode == 1 or self.ds_mode == 2:
                    rs_instance.weight = rule_weight

                rule_list[consequent_idx].append(
                    rs_instance)

            
        antecedents = self._decode_antecedents(x, fuzzy_type)

        for i in range(self.n_classes):
            if fuzzy_type == fs.FUZZY_SETS.t1:
                rule_base = rules.RuleBaseT1(antecedents, rule_list[i])
            elif fuzzy_type == fs.FUZZY_SETS.t2:
                rule_base = rules.RuleBaseT2(antecedents, rule_list[i])
            elif fuzzy_type == fs.FUZZY_SETS.gt2:  # pragma: no branch - the fuzzy types are t1, t2 and gt2
                rule_base = rules.RuleBaseGT2(antecedents, rule_list[i])
            

            if i == 0:
                res = rules.MasterRuleBase([rule_base], self.classes_names, ds_mode=self.ds_mode, allow_unknown=self.allow_unknown)
            else:
                res.add_rule_base(rule_base)

        res.rename_cons(self.classes_names)
        res.class_priors = self._class_priors

        return res
    

    def _evaluate_slow(self, x: np.array, out: dict, *args, **kwargs):
        """
        Args:
            x: array of train samples. x shape = features
                those features are the parameters to optimize.
            out: dict where the F field is the fitness. It is used from the outside.
        """
        ruleBase = self._construct_ruleBase(x, self.fuzzy_type)
        standard_loss = getattr(self.fitness_func, '__func__', None) is FitRuleBase.fitness_func

        # The built-in objective scores empty rule bases itself; custom losses never see them.
        # The built-in objective asks for this candidate's firing several times on the same ``self.X``: inside the
        # scope it is computed once. The scope ends with the candidate, so no table outlives the rule base it was
        # computed for. A custom loss runs outside it, as before: it may edit in place what it is handed (the firing,
        # the data, the rules) and ask again.
        with (ruleBase._firing_cache_scope() if standard_loss else contextlib.nullcontext()):
            if standard_loss or len(ruleBase.get_rules()) > 0:
                if not standard_loss:
                    evaluator = evr.evalRuleBase(
                        ruleBase, self.X, self.y, precomputed_truth=self._precomputed_truth)
                    evaluator.add_rule_weights()
                score = self.fitness_func(ruleBase, self.X, self.y, self.tolerance, self.alpha_, self.beta_, self._precomputed_truth)
            else:
                score = 0.0
        
        out["F"] = self._objectives(score)


    def _objectives(self, score):
        """The minimized objective values of a fitness score, or of the Pareto pair of scores."""
        if self.pareto:
            quality, compactness = score
            return np.array([1 - quality, compactness])
        return 1 - score

    
    #: Set to False to force the object decoder, for benchmarks and parity tests.
    array_evaluation = True

    #: Samples per batch when candidates stream their samples (``batch_size``),
    #: and the running NumPy's summation order that streaming reproduces; the
    #: latter stays None while every sample is scored at once.
    batch_size = None
    _streamed_summation = None

    #: Device types on which populations may be scored by the exact PyTorch
    #: objective. Scoring CPU tensors gains nothing over the NumPy routes, so
    #: only CUDA is enabled; parity tests add 'cpu' to run the same code.
    torch_devices = ('cuda',)

    def _standard_population_objective(self, *args, **kwargs) -> bool:
        """
        Whether whole populations have an exact batched Type-1 objective.

        True for the unmodified built-in objective with ``ds_mode`` 0 or 1,
        numeric labels, no external runner and no samples streamed in batches
        (``batch_size``: these routes hold every sample's firing strengths),
        with fixed or optimized partitions alike. The individual routes add
        their own requirements: the CPU batched route needs dense rules (it
        decodes ``(candidates, rules, features)`` arrays), while the device
        route holds each rule's conditions and serves sparse rules too.
        """
        if type(self) is not FitRuleBase or not self.array_evaluation or args or kwargs:
            return False
        if (getattr(self._evaluate, '__func__', None) is not _BATCH_SCALAR_EVALUATE
                or getattr(self._array_score, '__func__', None) is not _BATCH_ARRAY_SCORE):
            return False
        standard_loss = getattr(self.fitness_func, '__func__', None) is FitRuleBase.fitness_func
        return (standard_loss and np.asarray(self.y).dtype.kind in 'biuf'
                and self.fuzzy_type == fs.FUZZY_SETS.t1
                and self.ds_mode in (0, 1)
                and not self._external_elementwise_runner
                and not self.pareto
                and self._streamed_summation is None)


    def _can_batch_population(self, *args, **kwargs) -> bool:
        """Whether this fit context can use the private C01 evaluator (fixed partitions, dense rules)."""
        return (self.lvs is not None and hasattr(self, '_fitness_cache') and self.rule_format != 'sparse'
                and self._standard_population_objective(*args, **kwargs))


    def _population_scores(self, X: np.ndarray, *args, **kwargs) -> Optional[np.ndarray]:
        """Score an eligible small fixed-partition population, or return None."""
        if not self._can_batch_population(*args, **kwargs):
            return None
        packed = self._packed_memberships()
        if packed is None:
            return None
        popfit = _population_module()
        values = np.asarray(X)
        if values.ndim != 2 or values.dtype.kind not in 'biuf':
            return None
        integer_values = values.astype(int)
        term_counts = np.asarray(self.n_term_codes)
        return popfit.score_population(
            integer_values, packed, np.asarray(self.y), self.nRules, self.nAnts,
            self.X.shape[1], self.n_classes, term_counts,
            self._consequent_pointer(self.fuzzy_type), self.ds_mode,
            self.allow_unknown, self.tolerance, self.alpha_, self.beta_,
            self._label_domain(), getattr(self, '_firing_cache', None),
            max_conditions=self._max_conditions)


    def _population_chunks(self, population: int):
        """
        Split a population into chunks whose intermediates fit the budget.

        Candidates are scored independently, so chunking cannot change a
        result.  A trailing single candidate is merged into the previous chunk
        because the batched route needs at least two; that overshoots the
        budget by one candidate at most.
        """
        popfit = _population_module()
        chunk = popfit.chunk_size(len(self.X), self.nRules, self.X.shape[1])
        if chunk < 2 or population < 2:
            return None
        bounds = list(range(0, population, chunk))
        if len(bounds) > 1 and population - bounds[-1] == 1:
            bounds.pop()
        return [slice(start, min(start + chunk, population))
                for start in bounds[:-1]] + [slice(bounds[-1], population)]


    def _batched_scores(self, genes: np.ndarray, *args, **kwargs):
        """Score candidates through the batched route, chunked, or None."""
        chunks = self._population_chunks(len(genes))
        if chunks is None:
            return None
        parts = []
        for piece in chunks:
            scored = self._population_scores(genes[piece], *args, **kwargs)
            if scored is None:
                return None
            parts.append(scored)
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


    def _scalar_scores(self, genes: np.ndarray) -> np.ndarray:
        """Score candidates one at a time, exactly as the scalar route does."""
        scored = np.empty(len(genes))
        target = {}
        for index, gene in enumerate(genes):
            self._evaluate(gene, target)
            scored[index] = target['F']
        return scored


    def _evaluate_elementwise(self, X, out, *args, **kwargs):
        """Use population scoring when it measures faster, else stay scalar."""
        values = np.asarray(X)
        cache = getattr(self, '_fitness_cache', None)
        if cache is None:
            runner_cache = getattr(self, '_runner_cache', None)
            if runner_cache is not None and values.ndim == 2 and '_full_rows' not in self.__dict__:
                return self._evaluate_with_runner_cache(values, out, runner_cache, *args, **kwargs)
        if (cache is None or values.ndim != 2
                or not self._can_batch_population(*args, **kwargs)
                or self._population_chunks(len(values)) is None):
            return super()._evaluate_elementwise(X, out, *args, **kwargs)
        fitness = self._cached_population(
            values, cache,
            lambda fresh: self._score_fresh(fresh, len(values), *args, **kwargs))
        if fitness is None:
            return super()._evaluate_elementwise(X, out, *args, **kwargs)
        out['F'] = fitness


    def _evaluate_with_runner_cache(self, values: np.ndarray, out: dict, cache, *args, **kwargs) -> None:
        """
        ``Problem._evaluate_elementwise`` handing the runner only the genotypes it has not scored.

        The lookups and the stores happen here, on the main thread; the workers evaluate without a cache. The
        runner receives the first occurrence of each unseen genotype, in population order, and every other
        candidate takes the value of an earlier one (the objective is a pure function of the chromosome and the
        rows, and draws no random numbers). The values are assembled in population order exactly as
        ``Problem._evaluate_elementwise`` does.
        """
        elements = [None] * len(values)
        keys, fresh, copies, first = {}, [], [], {}
        for index, gene in enumerate(values):
            key = cache.key(gene)
            cached = cache.get(key)
            if cached is not None:
                elements[index] = {'F': cached}
            elif key is not None and key in first:
                copies.append((index, first[key]))
            else:
                if key is not None:
                    first[key] = index
                keys[index] = key
                fresh.append(index)
        if fresh:
            function = self.elementwise_func(self, args, kwargs)
            for index, element in zip(fresh, self.elementwise_runner(function, values[fresh])):
                elements[index] = element
                cache.put(keys[index], element['F'])
        for index, source in copies:
            elements[index] = {'F': elements[source]['F']}
        for element in elements:
            for key, value in element.items():
                if out.get(key, None) is None:
                    out[key] = []
                out[key].append(value)
        for key in out:
            if out[key] is not None:
                out[key] = np.array(out[key])


    def _cached_population(self, values: np.ndarray, cache, score: Callable) -> Optional[np.ndarray]:
        """
        Fitness of a population, scoring each uncached genotype only once.

        Genotypes in the fitness cache are not rescored, and a genotype repeated
        within the population is scored at its first occurrence and copied to
        the others. ``score`` receives the remaining genotypes in population
        order; if it returns None nothing is cached and None is returned.
        """
        fitness = np.empty(len(values))
        keys, fresh, copies, first = [], [], [], {}
        for index, gene in enumerate(values):
            key = cache.key(gene)
            keys.append(key)
            cached = cache.get(key)
            if cached is not None:
                fitness[index] = cached
            elif key is not None and key in first:
                copies.append((index, first[key]))
            else:
                if key is not None:
                    first[key] = index
                fresh.append(index)
        # Calling a scorer with an empty population would decline the batched
        # route's ``population >= 2`` contract and needlessly send the whole
        # population through scalar evaluation again.
        if fresh:
            scored = score(values[fresh])
            if scored is None:
                return None
            fitness[fresh] = scored
            for index, value in zip(fresh, scored):
                cache.put(keys[index], value)
        for index, source in copies:
            fitness[index] = fitness[source]
        return fitness


    def _score_fresh(self, fresh: np.ndarray, population: int, *args, **kwargs):
        """
        Score uncached candidates on the chosen route, or None to fall back.

        While the probe is undecided each generation runs wholly on the route it
        nominates, and its cost per candidate is recorded.  ``_scalar_scores``
        fills the fitness cache itself, so its results are re-cached harmlessly
        by the caller with identical values.
        """
        popfit = _population_module()
        probe = self._route_probe_state(population)
        route = probe.route(len(fresh)) if probe is not None else None

        if route is None:
            if probe is not None and probe.decision == popfit._RouteProbe.SCALAR:
                return self._scalar_scores(fresh)
            batched = self._batched_scores(fresh, *args, **kwargs)
            return None if batched is None else 1 - batched

        start = time.perf_counter()
        if route == popfit._RouteProbe.SCALAR:
            scored = self._scalar_scores(fresh)
        else:
            batched = self._batched_scores(fresh, *args, **kwargs)
            if batched is None:
                return None
            scored = 1 - batched
        probe.record(route, time.perf_counter() - start, len(fresh))
        return scored


    def _route_probe_state(self, population: int):
        """
        The fit-local route probe, created on first use, or None.

        A stored calibration profile, if the user has run the offline campaign
        on this machine and it covers this workload, settles the probe before it
        measures anything.  Both routes give identical results either way, so
        this only decides which one runs.
        """
        if not hasattr(self, '_route_probe'):
            return None
        if self._route_probe is None:
            popfit = _population_module()
            probe = popfit._RouteProbe()
            from . import _dispatch_profile
            stored = _dispatch_profile.decision_for(
                len(self.X), self.nRules, self.X.shape[1], population)
            if stored is not None:
                probe.decision = (popfit._RouteProbe.BATCH if stored == 'batch'
                                  else popfit._RouteProbe.SCALAR)
            self._route_probe = probe
        return self._route_probe


    def _evaluate_gene_population(self, genes: np.ndarray, device=None) -> tuple:
        """
        Fitness of a whole population, for backends that evaluate populations.

        EvoX hands over a generation at once. Inside a fit's cache scope, cached
        and repeated genotypes are scored once and the rest go to the fastest
        exact route: scalar, batched or, on ``device``, the PyTorch objective.
        Outside that scope each candidate is evaluated in turn. Every value is
        what ``_evaluate`` computes for that chromosome.

        Args:
            genes: integer chromosomes, one per row.
            device: the backend's torch device, or None.

        Returns:
            ``(fitness, on_device)``, where ``on_device`` tells whether the
                device objective scored any candidate.
        """
        values = np.asarray(genes)
        cache = getattr(self, '_fitness_cache', None)
        if cache is None or values.ndim != 2 or values.dtype.kind not in 'biu':
            return self._scalar_scores(values), False
        on_device = False

        def score(fresh):
            nonlocal on_device
            fitness, used = self._score_on_best_route(fresh, len(values), device)
            on_device = on_device or used
            return fitness

        return self._cached_population(values, cache, score), on_device


    def _score_on_best_route(self, fresh: np.ndarray, population: int, device=None) -> tuple:
        """
        Score uncached candidates on the CPU or on a verified device.

        The device objective is trusted only once it has reproduced the CPU
        scores of a sample of candidates. The first generation large enough is
        scored on the device while that sample is also scored on the CPU; a
        single difference gives the generation the CPU's scores and keeps the
        fit on the CPU for good. Once trusted, which route runs is a speed
        question settled like the scalar/batched choice.

        Returns:
            ``(fitness, on_device)``.
        """
        route = self._device_route_state(device)
        if route is None or route.rejected:
            return self._score_fresh_on_cpu(fresh, population), False
        if not route.verified:
            if len(fresh) < route.MIN_CANDIDATES:
                return self._score_fresh_on_cpu(fresh, population), False
            sample = fresh[:route.VERIFY_CANDIDATES]
            # The scalar route keeps this short sample out of the scalar/batched
            # probe; every CPU route computes identical values.
            start = time.perf_counter()
            expected = self._scalar_scores(sample)
            cpu_seconds = (time.perf_counter() - start) / len(sample)
            start = time.perf_counter()
            fitness = self._device_fitness(route.objective, fresh)
            device_seconds = (time.perf_counter() - start) / len(fresh)
            if route.verify(expected, fitness[:len(sample)], cpu_seconds, device_seconds):
                return fitness, True
            fitness[:len(sample)] = expected
            if len(fresh) > len(sample):
                fitness[len(sample):] = self._score_fresh_on_cpu(fresh[len(sample):], population)
            return fitness, False

        choice = route.probe.route(len(fresh))
        use_device = (route.probe.decision if choice is None else choice) == route.DEVICE
        start = time.perf_counter()
        if use_device:
            fitness = self._device_fitness(route.objective, fresh)
        else:
            fitness = self._score_fresh_on_cpu(fresh, population)
        if choice is not None:
            route.probe.record(choice, time.perf_counter() - start, len(fresh))
        return fitness, use_device


    def _score_fresh_on_cpu(self, fresh: np.ndarray, population: int) -> np.ndarray:
        """Score candidates on the fastest exact CPU route."""
        if self._can_batch_population() and self._population_chunks(population) is not None:
            scored = self._score_fresh(fresh, population)
            if scored is not None:
                return scored
        return self._scalar_scores(fresh)


    def _device_fitness(self, objective, genes: np.ndarray) -> np.ndarray:
        """Device objective fitness, with declined candidates scored on the CPU."""
        scores, declined = objective.score(genes)
        fitness = 1 - scores
        if np.any(declined):
            fitness[declined] = self._scalar_scores(genes[declined])
        return fitness


    def _device_route_state(self, device):
        """
        The fit-local device route, created on first use, or None.

        Like the route probe it exists only inside a fit's cache scope, and only
        for device types in ``torch_devices`` and problems the exact PyTorch
        objective can represent.
        """
        if device is None or not hasattr(self, '_torch_route'):
            return None
        if self._torch_route is None:
            self._torch_route = False
            if self._standard_population_objective():
                try:
                    import torch
                    torchfit = _torch_module()
                except ImportError:
                    return None
                if torch.device(device).type in self.torch_devices:
                    objective = torchfit.TorchObjective.build(self, device)
                    if objective is not None:
                        self._torch_route = torchfit.DeviceRoute(objective)
        return self._torch_route or None


    def _activate_rows(self, rows: np.ndarray) -> None:
        """
        Make the training samples ``rows`` the problem's data until ``_restore_rows``.

        For a training subset that grows during the search. The memberships of
        fixed partitions are sliced from the ones computed for the fit; the
        normalization domain of optimized partitions stays that of all the
        samples, so a chromosome decodes to the same partitions on every subset.
        The fitness cache keeps its scores: a chromosome keeps the score of the
        subset it was first scored on, as the surviving parents do, and the
        many repeats of a converging population are not scored again.
        ``_restore_rows`` forgets them.
        """
        if not hasattr(self, '_full_rows'):
            self._full_rows = (self.X, self.y, self._precomputed_truth)
        X, y, truth = self._full_rows
        self.X, self.y = X[rows], np.asarray(y)[rows]
        self._precomputed_truth = None if truth is None else [feature[:, rows] for feature in truth]
        self._forget_row_state(keep_scores=True)


    def _restore_rows(self) -> None:
        """Give the problem back every training sample after ``_activate_rows``."""
        if hasattr(self, '_full_rows'):
            self.X, self.y, self._precomputed_truth = self._full_rows
            del self._full_rows
            self._forget_row_state(keep_scores=False)


    def _forget_row_state(self, keep_scores: bool) -> None:
        """Drop what was computed on the previous rows, but the cached scores if ``keep_scores``."""
        self.__dict__.pop('_label_domain_cache', None)
        self.__dict__.pop('_packed_memberships_cache', None)
        self.__dict__.pop('_rule_major_cache', None)
        for name in (('_firing_cache', '_rule_rows') if keep_scores
                     else ('_fitness_cache', '_firing_cache', '_rule_rows')):
            cache = getattr(self, name, None)
            if cache is not None:
                cache.clear()
        # Route measurements and device copies of the data depend on the rows too.
        for name in ('_route_probe', '_torch_route'):
            if hasattr(self, name):
                setattr(self, name, None)
        if self._streamed_summation is not None:
            from . import _streamed_fitness as streamfit
            self._streamed_summation = streamfit.Summation(self._streamed_summation.buffers)


    def _label_domain(self):
        """
        Returns the fit-local integer label layout used by the macro F1, or None.

        The training labels of a problem do not change during its optimization,
        exactly like its precomputed memberships.
        """
        if not hasattr(self, '_label_domain_cache'):
            from ._fitness import _LabelDomain
            self._label_domain_cache = _LabelDomain.build(self.y, self.n_classes)
        return self._label_domain_cache


    def _packed_memberships(self) -> Optional[tuple]:
        """
        Returns the packed gather table for fixed partitions, or None.

        Precomputed partitions do not change during a problem's optimization, so
        the table is built once instead of once per candidate. Optimized
        partitions get None: their memberships differ per candidate.
        """
        if not hasattr(self, '_packed_memberships_cache'):
            table = None
            if self.lvs is not None and self._precomputed_truth is not None:
                table = rules.pack_membership_table(
                    self._precomputed_truth, len(self.X),
                    (2,) if self.fuzzy_type == fs.FUZZY_SETS.t2 else ())
            self._packed_memberships_cache = table
        return self._packed_memberships_cache


    def _array_score(self, x: np.array, **kwargs) -> Optional[float]:
        """
        Score a chromosome without building rule objects, or None if unsupported.

        Returning None means the candidate leaves the supported case and the
        ordinary object decoder must evaluate it instead.
        """
        if not self.array_evaluation or type(self) is not FitRuleBase or kwargs:
            return None
        if self.X.shape[1] == 0 or self.fuzzy_type not in (fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2):
            return None
        from . import _array_fitness as arrfit

        if self.lvs is None:
            term_counts = np.asarray(self.n_term_codes)
        elif isinstance(self.lvs, (list, tuple)):
            term_counts = np.asarray(self.n_term_codes)
        else:
            return None  # Other partition containers keep the object decoder.
        try:
            x = np.array(list(x.values())).astype(int)
        except AttributeError:
            x = x.astype(int)
        rule_major = self._rule_major_route()
        conditions = self._gathers_conditions() or rule_major
        decoded = arrfit.decode_rule_arrays(
            x, self.nRules, self.nAnts, self.X.shape[1], self.n_classes,
            term_counts, self.ds_mode, self._consequent_pointer(self.fuzzy_type),
            sparse=conditions)
        if decoded is None and rule_major and not self._gathers_conditions():
            # The condition rows decline genes the dense decoder scores: leave those to the dense route.
            rule_major = conditions = False
            decoded = arrfit.decode_rule_arrays(
                x, self.nRules, self.nAnts, self.X.shape[1], self.n_classes,
                term_counts, self.ds_mode, self._consequent_pointer(self.fuzzy_type), sparse=False)
        if decoded is None:
            return None
        if self._streamed_summation is not None:
            return self._streamed_array_score(x, decoded)
        if rule_major:
            return self._rule_major_score(x, decoded)
        packed = None
        if self.lvs is None and conditions:
            # Only the features some rule uses: their partitions and memberships, the same values.
            used = np.zeros(self.X.shape[1], dtype=bool)
            used[decoded.antecedents.features[decoded.antecedents.features >= 0]] = True
            antecedents = self._decode_antecedents(x, self.fuzzy_type, used)
            truth = rules._used_antecedents_memberships(antecedents, self.X, used)
        elif self.lvs is None:
            antecedents = self._decode_antecedents(x, self.fuzzy_type)
            tail = (2,) if self.fuzzy_type == fs.FUZZY_SETS.t2 else ()
            packed = rules.pack_membership_table_from_variables(
                antecedents, self.X, tail)
            truth = (self._precomputed_truth if packed is not None
                     else rules.compute_antecedents_memberships(antecedents, self.X))
        else:
            truth = self._precomputed_truth
            packed = self._packed_memberships()
        if truth is None and packed is None:
            return None
        return arrfit.score_candidate(
            decoded, truth, self.X, self.y, self.n_classes, self.ds_mode,
            self.allow_unknown, self.tolerance, self.alpha_, self.beta_,
            self.fuzzy_type == fs.FUZZY_SETS.t2, self._label_domain(),
            getattr(self, '_firing_cache', None), packed,
            max_conditions=self._max_conditions, pareto=self.pareto)

    #: Rows from which the rule-major evaluation (``_rule_major_score``) is used. Both routes give the same scores
    #: bit for bit, so the choice only moves time, and it is made on the problem's shape, never by timing. Measured
    #: per candidate on 3 to 20 features and 10 to 60 rules: equal at 30 rows, quicker from 100 rows (1.1x to 1.5x
    #: there, 1.5x at about 1,000 rows, 2.8x from 8,000), whatever the number of features.
    rule_major_min_rows = 100

    def _rule_major_route(self) -> bool:
        """
        Whether a candidate is scored by ``_rule_major_score``: Type-1 sets with optimised partitions of single
        terms (no ordinal or compound conditions), numeric data, no streaming, and enough rows for the
        rule-major table to beat the gather (see ``rule_major_min_rows``). Every other problem keeps the existing
        routes.
        """
        if (self.lvs is not None or self.fuzzy_type != fs.FUZZY_SETS.t1 or self._streamed_summation is not None
                or any(self.ordinal_variables) or self.compound_variables):
            return False
        X = self.X
        if not isinstance(X, np.ndarray) or X.ndim != 2 or X.dtype.kind not in 'biuf':
            return False
        return len(X) >= self.rule_major_min_rows

    def _rule_major_constants(self):
        """The fit-constant inputs of ``_rule_major_score`` for the current rows, built on first use."""
        constants = self.__dict__.get('_rule_major_cache')
        if constants is None or constants.X is not self.X or constants.y is not self.y:
            from . import _array_fitness as arrfit
            minimum, maximum, _ = self._normalization_domain()
            constants = arrfit._FitConstants(self.X, self.y, minimum, maximum, self.categorical_boolean_mask,
                                             self.categorical_variables)
            self._rule_major_cache = constants
        return constants

    def _rule_major_score(self, x: np.ndarray, decoded) -> Optional[float]:
        """
        ``_array_score`` for decoded condition rows on a rule-major firing table: only the partitions and the
        terms some rule reads are built, from the clipped columns and categorical memberships kept once per
        problem. Same scores as the gather route, bit for bit.
        """
        from . import _array_fitness as arrfit

        constants = self._rule_major_constants()
        rule_rows = self._rule_row_cache()
        genes = arrfit.GeneKeys(x, self._partition_gene_slices())

        def term_rows(used: np.ndarray):
            parameters = self._decode_t1_parameters(x, used)
            return lambda feature, code: (constants.categorical_row(feature, code) if constants.is_categorical(feature)
                                          else constants.parameter_row(parameters[feature], feature, code))

        table = None
        if len(decoded.consequents):
            if rule_rows is None:
                features = decoded.antecedents.features
                used = np.zeros(self.X.shape[1], dtype=bool)
                used[features[features >= 0]] = True
                table = rules._rule_major_firing(decoded.antecedents, term_rows(used), len(self.X))
            else:
                table = arrfit.cached_rule_major_firing(
                    decoded.antecedents, arrfit.rule_row_keys(decoded.antecedents, genes), rule_rows, term_rows,
                    len(self.X))
        return arrfit.score_candidate_rule_major(
            decoded, table, self.y, constants.class_rows, self.n_classes, self.ds_mode, self.allow_unknown,
            self.tolerance, self.alpha_, self.beta_, self._label_domain(), max_conditions=self._max_conditions,
            pareto=self.pareto)

    def _rule_row_cache(self):
        """
        The cache of firing rows installed for this fit (see ``_fitness_cache_scope``), sized to the current rows, or
        None outside a fit. It serves the rule-major route, which starts at ``rule_major_min_rows``: measured on
        credit-g, heloc and 100-row data the cache is quicker per candidate at every size that route reaches, so it
        needs no threshold of its own.
        """
        cache = getattr(self, '_rule_rows', None)
        if cache is not None:
            cache.fit_to(len(self.X))
        return cache

    def _partition_gene_slices(self) -> list:
        """
        ``(start, stop)`` of each feature's partition genes in a chromosome, None for a categorical feature (its
        partition is crisp and no gene changes it). The offsets are those ``_decode_membership_functions`` walks.
        """
        slices = self.__dict__.get('_partition_gene_slices_cache')
        if slices is None:
            slices, pointer = [], 2 * self.nAnts * self.nRules
            for feature, n_terms in enumerate(self.n_lv_possible):
                width = _partition_genes(n_terms, self.fuzzy_type)
                categorical = self.categorical_boolean_mask is not None and self.categorical_boolean_mask[feature]
                slices.append(None if categorical else (pointer, pointer + width))
                pointer += width
            self._partition_gene_slices_cache = slices
        return slices

    #: The array evaluation gathers each rule's conditions only (``rules._ConditionRows``), instead of a code per
    #: feature, when the rules are sparse or the features outnumber the antecedent slots of a rule (``nAnts``)
    #: more than this many times. Both give the same scores bit for bit; the dense gather is quicker on narrow
    #: data, the conditions on wide data, where the dense one multiplies a don't-care per feature (measured with
    #: 30 rules of 4 slots: even at 6 features, the conditions 1.2 to 2.8 times quicker at 8 to 24).
    condition_gather_ratio = 1.5

    def _gathers_conditions(self) -> bool:
        """Whether the array evaluation decodes candidates into their conditions (see ``condition_gather_ratio``)."""
        return self.rule_format == 'sparse' or self.X.shape[1] > self.condition_gather_ratio * self.nAnts

    def _check_batch_size(self, batch_size) -> None:
        """Validate ``batch_size`` and measure the summation order streaming reproduces."""
        if (isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer))
                or batch_size < 1):
            raise ValueError(f'batch_size must be None or a positive integer, got {batch_size!r}.')
        if self.fuzzy_type not in (fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2):
            raise ValueError(f'batch_size supports Type-1 and interval Type-2 fuzzy sets, not {self.fuzzy_type}.')
        if batch_size >= len(self.X):
            return  # A single batch holds every sample: nothing changes.
        from . import _streamed_fitness as streamfit
        summation = streamfit.Summation.measure()
        if summation is None:
            raise ValueError(f'batch_size is unavailable with NumPy {np.__version__}: it sums arrays in an order '
                             'streamed scoring does not reproduce, so batches could change the scores. '
                             'Use batch_size=None.')
        self._streamed_summation = summation


    def _streamed_array_score(self, x: np.ndarray, decoded) -> Optional[float]:
        """
        ``_array_score`` holding the firing strengths of ``batch_size`` samples at a time.

        Fixed partitions slice the memberships computed once for the fit;
        optimized ones are evaluated on each batch of ``X`` in every pass. A
        membership depends only on its own sample, so both give the values of
        the whole data.
        """
        from . import _streamed_fitness as streamfit

        interval = self.fuzzy_type == fs.FUZZY_SETS.t2
        tail = (2,) if interval else ()
        if self.lvs is None:
            variables = self._decode_antecedents(x, self.fuzzy_type)

            def memberships(start, stop):
                part = self.X[start:stop]
                packed = rules.pack_membership_table_from_variables(variables, part, tail)
                if packed is not None:
                    return None, packed
                return rules.compute_antecedents_memberships(variables, part), None
        else:
            truth, packed = self._precomputed_truth, self._packed_memberships()

            def memberships(start, stop):
                if packed is not None:
                    table, offsets, lengths = packed
                    return None, (table[start:stop], offsets, lengths)
                return [[values[start:stop] for values in feature] for feature in truth], None

        def firing_rows(antecedents, start, stop):
            batch_truth, batch_packed = memberships(start, stop)
            return rules._gather_firing_from_arrays(antecedents, batch_truth, stop - start, tail,
                                                    batch_packed)

        return streamfit.score_candidate(
            decoded, firing_rows, self.y, self.n_classes, self.ds_mode, self.allow_unknown,
            self.tolerance, self.alpha_, self.beta_, interval, self._label_domain(),
            self.batch_size, self._streamed_summation,
            max_conditions=self._max_conditions, pareto=self.pareto)

    def _evaluate(self, x: np.array, out: dict, *args, **kwargs):
        """Use reusable T1/T2 fitness primitives for the built-in objective only."""
        standard_loss = getattr(self.fitness_func, '__func__', None) is FitRuleBase.fitness_func
        numeric_labels = np.asarray(self.y).dtype.kind in 'biuf'
        if standard_loss and numeric_labels and self.fuzzy_type in (fs.FUZZY_SETS.t1, fs.FUZZY_SETS.t2):
            from ._fitness import score_rulebase
            cache = getattr(self, '_fitness_cache', None)
            key = cache.key(x) if cache is not None else None
            cached = cache.get(key) if cache is not None else None
            if cached is not None:
                out['F'] = cached
                return
            score = self._array_score(x, **kwargs)
            if score is None:
                rulebase = self._construct_ruleBase(x, self.fuzzy_type)
                score = score_rulebase(
                    rulebase, self.X, self.y, self.tolerance,
                    self.alpha_, self.beta_, self._precomputed_truth,
                    max_conditions=self._max_conditions, pareto=self.pareto)
            out['F'] = self._objectives(score)
            if cache is not None:
                cache.put(key, out['F'])
        elif standard_loss:
            self._evaluate_objects_cached(x, out, *args, **kwargs)
        else:
            self._evaluate_slow(x, out, *args, **kwargs)


    def _evaluate_objects_cached(self, x: np.array, out: dict, *args, **kwargs):
        """
        The built-in objective on the object route (general Type-2, non-numeric labels), through the genotype cache.

        The objective is a pure function of the chromosome and the rows, so a chromosome scored before gets the same
        value. While a growing-data schedule holds a subset of the rows, scores are neither read nor stored: the
        numeric route keeps the scores of earlier subsets, and this route never did.
        """
        cache = getattr(self, '_fitness_cache', None)
        if cache is None or '_full_rows' in self.__dict__:
            return self._evaluate_slow(x, out, *args, **kwargs)
        key = cache.key(x)
        cached = cache.get(key)
        if cached is not None:
            out['F'] = cached
            return
        self._evaluate_slow(x, out, *args, **kwargs)
        cache.put(key, out['F'])


    def fitness_func(self, ruleBase: rules.RuleBase, X:np.array, y:np.array, tolerance:float, alpha:float=0.0, beta:float=0.0, precomputed_truth:np.array=None) -> float:
        """
        Fitness function for the optimization problem.

        Args:
            ruleBase: RuleBase object
            X: array of train samples. X shape = (n_samples, n_features)
            y: array of train labels. y shape = (n_samples,)
            tolerance: float. Dominance score below which rules are pruned.
            alpha: float. Weight of the compactness penalty (see ``BaseFuzzyRulesClassifier.reparametrize_loss``).
            beta: float. Weight of the class-coverage penalty.
            precomputed_truth: np array. If given, it will be used as the truth values for the evaluation.

        Returns:
            float. Fitness value: macro F1 minus the penalties. For a Pareto problem, the pair
            ``(macro F1 minus the coverage penalty, compactness)`` instead.
        """
        from ._fitness import score_rulebase_objects

        return score_rulebase_objects(ruleBase, X, y, tolerance, alpha, beta, precomputed_truth,
                                      max_conditions=self._max_conditions, pareto=self.pareto)


class _MixtureSearchProblem(FitRuleBase):
    """
    ``FitRuleBase`` whose candidates are scored by ``rule_mixture.MixtureObjective`` (``mixture_search``).

    Only ``_evaluate`` differs: it decodes the candidate with the object decoder and scores the mixture
    fitted on it. Not being ``FitRuleBase`` itself, it gets none of the fit-local caches or population
    routes, which only reproduce the built-in objective.
    """

    mixture_objective = None
    #: Chromosome bytes -> memo key of the objective, installed for the length of a fit by
    #: ``_fitness._mixture_genotype_scope``.
    _mixture_genotypes = None

    def _evaluate(self, x, out: dict, *args, **kwargs):
        objective, genotypes = self.mixture_objective, self._mixture_genotypes
        genotype = None if genotypes is None else genotypes.key(x)
        key = genotypes.get(genotype) if genotype is not None else None
        if key is not None and key in objective.cache:
            # The chromosome was decoded before and its rule base's score is in the objective's memo: the score
            # ``score`` would return after decoding it again. Without it in the memo (which is full) it is scored.
            score = objective.cache[key]
        else:
            rule_base = self._construct_ruleBase(x, self.fuzzy_type)
            score = objective.score(
                rule_base, self.X, self.y, self.tolerance, self.alpha_, self.beta_, self._precomputed_truth)
            if genotype is not None:
                genotypes.put(genotype, objective.last_key)
        out['F'] = self._objectives(score)


def _population_module():
    """Import the private population evaluator lazily."""
    from . import _population_fitness as popfit
    return popfit


def _torch_module():
    """Import the private PyTorch objective lazily."""
    from . import _torch_fitness as torchfit
    return torchfit


# Population evaluation declines when either scalar oracle is monkeypatched.
# Besides keeping instrumentation meaningful, this makes benchmarks and parity
# tests able to select the old path without a public configuration flag.
_BATCH_SCALAR_EVALUATE = FitRuleBase._evaluate
_BATCH_ARRAY_SCORE = FitRuleBase._array_score
    

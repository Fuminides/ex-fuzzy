"""
Conformal Prediction for Fuzzy Rule-Based Classifiers

Provides prediction sets with coverage guarantees using split conformal prediction.
Supports both class-level and rule-level conformal prediction for explainable uncertainty.

Main Components:
    - ConformalFuzzyClassifier: Main classifier with conformal prediction
    - evaluate_conformal_coverage: Evaluation utility for coverage metrics

Key Features:
    - Wrap existing trained classifiers or create from scratch
    - Class-level conformal prediction (standard)
    - Rule-wise conformal prediction (explainable uncertainty)
    - Multiple nonconformity score strategies

Example:
    >>> from ex_fuzzy.conformal import ConformalFuzzyClassifier
    >>> # Wrap existing classifier
    >>> conf_clf = ConformalFuzzyClassifier(trained_clf)
    >>> conf_clf.calibrate(X_cal, y_cal)
    >>> pred_sets = conf_clf.predict_set(X_test, alpha=0.1)

    >>> # Or create from scratch
    >>> conf_clf = ConformalFuzzyClassifier(nRules=20, nAnts=4)
    >>> conf_clf.fit(X_train, y_train, X_cal, y_cal, n_gen=50)
"""

import contextlib

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from typing import Union, Optional, List, Dict

from . import fuzzy_sets as fs
from . import evolutionary_fit as evf
from . import rules


#: Test samples above which the calibration scores of a class are sorted to count them; fewer are compared with every
#: score (sorting costs more than comparing for a handful of samples).
_SORT_ABOVE_SAMPLES = 32
#: Elements of one block of comparisons of test scores with calibration scores.
_COMPARISON_BLOCK = 2 ** 22
#: Up to this many test scores, each is compared alone (building the matrix of comparisons costs more than it saves).
_COMPARE_ONE_BY_ONE = 4
#: Fewer test samples than this are handled by the loop over samples and classes (it is not slower for them).
_LOOP_BELOW_SAMPLES = 3


def _count_scores(cal_scores: np.ndarray, scores: np.ndarray, at_least: bool) -> np.ndarray:
    """
    For each score ``s`` of ``scores``, the number of calibration scores ``>= s`` (``at_least``) or ``<= s``.

    The counts are integers, so they are the same whether made by comparing or by searching a sorted copy. The
    sorted copy is used only for many samples and calibration scores without NaN; a NaN score is counted by no
    comparison, and a NaN calibration score by none either, which the sorted copy would not do.
    """
    n_scores, n_cal = len(scores), len(cal_scores)
    if n_scores > _SORT_ABOVE_SAMPLES and not np.isnan(cal_scores).any():
        ordered = np.sort(cal_scores)
        if at_least:
            return n_cal - np.searchsorted(ordered, scores, side='left')
        return np.where(np.isnan(scores), 0, np.searchsorted(ordered, scores, side='right'))
    compare = np.greater_equal if at_least else np.less_equal
    if n_scores <= _COMPARE_ONE_BY_ONE:
        return np.array([np.count_nonzero(compare(cal_scores, s)) for s in scores], dtype=np.int64)
    counts = np.empty(n_scores, dtype=np.int64)
    block = max(1, _COMPARISON_BLOCK // max(n_cal, 1))
    for start in range(0, n_scores, block):
        counts[start:start + block] = np.count_nonzero(compare(cal_scores[None, :], scores[start:start + block, None]), axis=1)
    return counts


class ConformalFuzzyClassifier(ClassifierMixin, BaseEstimator):
    """
    Conformal prediction wrapper for fuzzy rule-based classifiers.

    Can wrap an existing BaseFuzzyRulesClassifier or create one internally
    using the same parameter signature. Provides prediction sets with
    statistical coverage guarantees.

    Args:
        estimator (BaseFuzzyRulesClassifier or int, optional):
            The classifier to wrap, fitted or not; ``fit`` fits it when it is not
            fitted yet. An integer is taken as the ``nRules`` of a new classifier,
            and None creates one with the default nRules=30. The keyword
            ``clf_or_nRules`` is still accepted as an alias.
        score_type (str, default='membership'):
            Nonconformity score type:
            - 'membership': 1 - membership degree of true class (default)
            - 'association': 1 - max association degree for rules of true class
            - 'entropy': Entropy of class probability distribution
        **kwargs (dict):
            Additional parameters passed to BaseFuzzyRulesClassifier if creating new.
            Common parameters include: nAnts, fuzzy_type, n_linguistic_variables,
            tolerance, verbose, backend, etc.

    Attributes:
        score_type (str):
            The type of nonconformity score being used
        rule_base (MasterRuleBase):
            The rule base from the underlying classifier (property)
        nclasses_ (int):
            Number of classes (property)

    Examples:
        Wrap an existing trained classifier:

        >>> from ex_fuzzy.evolutionary_fit import BaseFuzzyRulesClassifier
        >>> from ex_fuzzy.conformal import ConformalFuzzyClassifier
        >>>
        >>> clf = BaseFuzzyRulesClassifier(nRules=20)
        >>> clf.fit(X_train, y_train, n_gen=50)
        >>>
        >>> conf_clf = ConformalFuzzyClassifier(clf)
        >>> conf_clf.calibrate(X_cal, y_cal)
        >>> pred_sets = conf_clf.predict_set(X_test, alpha=0.1)

        Create classifier from scratch:

        >>> conf_clf = ConformalFuzzyClassifier(nRules=20, nAnts=4)
        >>> conf_clf.fit(X_train, y_train, X_cal, y_cal, n_gen=50)
        >>> pred_sets = conf_clf.predict_set(X_test, alpha=0.1)

        Get rule-wise explanations:

        >>> results = conf_clf.predict_set_with_rules(X_test, alpha=0.1)
        >>> for r in results:
        ...     print(f"Prediction set: {r['prediction_set']}")
        ...     print(f"Rule contributions: {r['rule_contributions']}")
    """

    def __init__(self, estimator: Union[evf.BaseFuzzyRulesClassifier, int, None] = None,
                 score_type: str = 'membership',
                 **kwargs):

        if 'clf_or_nRules' in kwargs:
            estimator = kwargs.pop('clf_or_nRules')
        if isinstance(estimator, evf.BaseFuzzyRulesClassifier):
            # Wrapper mode - use existing classifier
            if kwargs:
                raise TypeError('Keyword arguments configure a new classifier; '
                                f'they cannot be used with an estimator: {sorted(kwargs)}')
            self._owns_clf = False
        else:
            # Creation mode - create new classifier. It is stored as the
            # estimator parameter, so get_params and clone see the same object.
            nRules = estimator if estimator is not None else kwargs.pop('nRules', 30)
            estimator = evf.BaseFuzzyRulesClassifier(nRules=nRules, **kwargs)
            self._owns_clf = True
        self.estimator = estimator

        if score_type not in ('membership', 'association', 'entropy'):
            raise ValueError(f"Unknown score_type: {score_type}. "
                           f"Expected one of: 'membership', 'association', 'entropy'")
        self.score_type = score_type
        self._calibrated = False
        self._calibration_scores = None
        self._thresholds = None  # Per-class thresholds
        self._rule_calibration = None  # Per-rule thresholds (for rule-wise)

    @property
    def clf(self) -> evf.BaseFuzzyRulesClassifier:
        """The underlying fuzzy classifier."""
        return self.estimator

    def _encode_labels(self, y) -> np.ndarray:
        """Class indexes of labels, through the classifier's classes_ when it has them."""
        y = np.asarray(y)
        classes = getattr(self.clf, 'classes_', None)
        if classes is None:
            # A classifier built from precomputed rules predicts consequent indexes.
            return y.astype(int)
        lookup = {label: index for index, label in enumerate(classes)}
        try:
            return np.fromiter((lookup[label] for label in y), dtype=int, count=len(y))
        except KeyError as error:
            raise ValueError(f'Label {error.args[0]!r} is not among the fitted classes {list(classes)}.') from None

    def _class_label(self, index: int):
        """The label of a class index, as the classifier was fitted with."""
        classes = getattr(self.clf, 'classes_', None)
        if classes is None:
            return int(index)
        label = classes[index]
        return label.item() if hasattr(label, 'item') else label

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_cal: np.ndarray = None, y_cal: np.ndarray = None,
            cal_size: float = 0.2,
            **fit_kwargs) -> 'ConformalFuzzyClassifier':
        """
        Fit the classifier and calibrate for conformal prediction.

        If X_cal/y_cal not provided, automatically splits X/y using cal_size.

        Args:
            X (array-like of shape (n_samples, n_features)):
                Training data
            y (array-like of shape (n_samples,)):
                Training labels
            X_cal (array-like of shape (n_cal_samples, n_features), optional):
                Calibration data. If None, split from X using cal_size.
            y_cal (array-like of shape (n_cal_samples,), optional):
                Calibration labels. If None, split from y using cal_size.
            cal_size (float, default=0.2):
                Fraction of data to use for calibration if X_cal not provided
            **fit_kwargs (dict):
                Parameters passed to clf.fit() (n_gen, pop_size, etc.)

        Returns:
            self (ConformalFuzzyClassifier):
                The fitted conformal classifier

        Examples:
            >>> conf_clf = ConformalFuzzyClassifier(nRules=20)
            >>> # Auto-split for calibration
            >>> conf_clf.fit(X, y, cal_size=0.2, n_gen=50)

            >>> # Or provide explicit calibration set
            >>> conf_clf.fit(X_train, y_train, X_cal, y_cal, n_gen=50)
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if X_cal is None:
            # Split data for calibration
            X, X_cal, y, y_cal = self._split_calibration(X, y, cal_size)
        else:
            X_cal = np.asarray(X_cal)
            y_cal = np.asarray(y_cal)

        # A wrapped classifier that is already fitted is only calibrated.
        if self._owns_clf or getattr(self.clf, 'rule_base', None) is None:
            self.clf.fit(X, y, **fit_kwargs)

        self.calibrate(X_cal, y_cal)
        return self

    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> 'ConformalFuzzyClassifier':
        """
        Calibrate conformal prediction thresholds using calibration set.

        Computes nonconformity scores on the calibration set and stores
        them for computing p-values during prediction.

        Args:
            X_cal (array-like of shape (n_cal_samples, n_features)):
                Calibration samples
            y_cal (array-like of shape (n_cal_samples,)):
                Calibration labels

        Returns:
            self (ConformalFuzzyClassifier):
                The calibrated conformal classifier

        Raises:
            ValueError:
                If the underlying classifier has not been fitted yet

        Examples:
            >>> # After fitting the base classifier separately
            >>> conf_clf = ConformalFuzzyClassifier(trained_clf)
            >>> conf_clf.calibrate(X_cal, y_cal)
        """
        X_cal = np.asarray(X_cal)
        y_cal = np.asarray(y_cal)

        # Check that the classifier is fitted
        if not hasattr(self.clf, 'rule_base') or self.clf.rule_base is None:
            raise ValueError("Classifier not fitted. Either wrap a trained classifier "
                           "or use fit() instead of calibrate().")

        # Compute nonconformity scores for calibration samples, by class index
        y_index = self._encode_labels(y_cal)
        # The class scores and the rule scores are both read from the association degrees of X_cal: the rule base
        # fires on it once for the two.
        with self._firing_scope():
            scores = self._compute_nonconformity_scores(X_cal, y_index)

            # Store scores grouped by true class
            self._calibration_scores = {}
            for class_idx in np.unique(y_index):
                mask = y_index == class_idx
                self._calibration_scores[int(class_idx)] = scores[mask]

            # Compute rule-wise calibration if applicable
            self._calibrate_rules(X_cal, y_index)

        self._calibrated = True
        return self

    def _firing_scope(self):
        """The wrapped rule base's firing cache scope: calls on the same data inside it fire the rules once."""
        scope = getattr(getattr(self.clf, 'rule_base', None), '_firing_cache_scope', None)
        return scope() if scope is not None else contextlib.nullcontext()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Standard point prediction (delegates to wrapped classifier).

        Args:
            X (array-like of shape (n_samples, n_features)):
                Test samples

        Returns:
            predictions (ndarray of shape (n_samples,)):
                Predicted class labels
        """
        return self.clf.predict(X)

    def predict_set(self, X: np.ndarray, alpha: float = 0.1) -> List[set]:
        """
        Predict conformal sets with coverage guarantee 1-alpha.

        Returns prediction sets that, under exchangeability assumptions,
        contain the true label with probability at least 1-alpha.

        Args:
            X (array-like of shape (n_samples, n_features)):
                Test samples
            alpha (float, default=0.1):
                Significance level. The coverage guarantee is 1-alpha.
                For example, alpha=0.1 gives 90% coverage.

        Returns:
            prediction_sets (list of sets):
                For each sample, the set of class labels in the prediction set (the labels
                the classifier was fitted with; class indexes for a classifier built from
                precomputed rules).
                Empty sets indicate high uncertainty for all classes.
                Sets with multiple classes indicate ambiguous predictions.

        Raises:
            ValueError:
                If the classifier is not calibrated

        Examples:
            >>> pred_sets = conf_clf.predict_set(X_test, alpha=0.1)
            >>> for i, pred_set in enumerate(pred_sets):
            ...     if len(pred_set) == 1:
            ...         print(f"Sample {i}: confident prediction {pred_set}")
            ...     elif len(pred_set) > 1:
            ...         print(f"Sample {i}: ambiguous between {pred_set}")
            ...     else:
            ...         print(f"Sample {i}: high uncertainty (empty set)")
        """
        if not self._calibrated:
            raise ValueError("Classifier not calibrated. Call calibrate() or fit() first.")

        X = np.asarray(X)
        n_samples = X.shape[0]
        n_classes = self.clf.nclasses_

        # Get soft scores for all classes
        nonconformity = self._class_nonconformity(X)  # (n_samples, n_classes)

        p_values = self._class_p_values(nonconformity, n_classes, alpha)
        if p_values is not None and p_values[0].shape[0] == n_samples:
            # The p-values of every sample and class at once; the sets are built from the accepted pairs, row by row.
            prediction_sets = [set() for _ in range(n_samples)]
            labels = {}
            for i, c in zip(*(index.tolist() for index in np.nonzero(p_values[0] > alpha))):
                if c not in labels:
                    labels[c] = self._class_label(c)
                prediction_sets[i].add(labels[c])
            return prediction_sets

        prediction_sets = []
        for i in range(n_samples):
            pred_set = set()
            for c in range(n_classes):
                # Compute p-value for class c
                score = nonconformity[i, c]
                p_value = self._compute_p_value(score, c)
                if p_value > alpha:
                    pred_set.add(self._class_label(c))
            prediction_sets.append(pred_set)

        return prediction_sets

    def predict_set_with_rules(self, X: np.ndarray, alpha: float = 0.1) -> List[Dict]:
        """
        Predict conformal sets with rule-level explanations.

        Returns prediction sets along with which rules contribute
        and their individual confidence levels. This provides
        explainable uncertainty quantification.

        Args:
            X (array-like of shape (n_samples, n_features)):
                Test samples
            alpha (float, default=0.1):
                Significance level (0.1 = 90% coverage)

        Returns:
            results (list of dicts):
                Each result dict includes keys:
                'prediction_set' (set of class labels),
                'rule_contributions' (list of per-rule contribution dicts with
                'rule_index', 'class', 'firing_strength', and 'rule_confidence'),
                and 'class_p_values' (dict mapping class label to p-value).

        Raises:
            ValueError:
                If the classifier is not calibrated

        Examples:
            >>> results = conf_clf.predict_set_with_rules(X_test[:5], alpha=0.1)
            >>> for i, r in enumerate(results):
            ...     print(f"Sample {i}:")
            ...     print(f"  Prediction set: {r['prediction_set']}")
            ...     print(f"  P-values: {r['class_p_values']}")
            ...     for contrib in r['rule_contributions'][:3]:
            ...         print(f"  Rule {contrib['rule_index']}: "
            ...               f"class={contrib['class']}, "
            ...               f"strength={contrib['firing_strength']:.3f}")
        """
        if not self._calibrated:
            raise ValueError("Classifier not calibrated. Call calibrate() or fit() first.")

        X = np.asarray(X)

        # Get per-rule association degrees. The class scores come from the same association degrees: the rule
        # base fires on X once for both.
        with self._firing_scope():
            rule_scores = self.clf.predict_proba_rules(X, truth_degrees=False)
            rule_consequents = self.clf.rule_base.get_consequents()
            nonconformity = self._class_nonconformity(X)

        n_samples = X.shape[0]
        explained = self._explain_with_rules(X, alpha, rule_scores, rule_consequents, nonconformity)
        if explained is not None:
            return explained

        results = []

        for i in range(n_samples):
            result = {
                'prediction_set': set(),
                'rule_contributions': [],
                'class_p_values': {}
            }

            # Compute p-values per class
            selected = set()
            for c in range(self.clf.nclasses_):
                score = nonconformity[i, c]
                p_value = self._compute_p_value(score, c)
                result['class_p_values'][self._class_label(c)] = p_value
                if p_value > alpha:
                    selected.add(c)
                    result['prediction_set'].add(self._class_label(c))

            # Get rule contributions for classes in prediction set
            for rule_idx, consequent in enumerate(rule_consequents):
                if consequent in selected:
                    rule_score = rule_scores[i, rule_idx]
                    if rule_score > 0:
                        result['rule_contributions'].append({
                            'rule_index': rule_idx,
                            'class': self._class_label(consequent),
                            'firing_strength': float(rule_score),
                            'rule_confidence': self._get_rule_confidence(rule_idx, rule_score)
                        })

            # Sort by firing strength (highest first)
            result['rule_contributions'].sort(key=lambda x: x['firing_strength'], reverse=True)
            results.append(result)

        return results

    def _class_nonconformity(self, X: np.ndarray) -> np.ndarray:
        """Nonconformity of every sample for every candidate class, for the chosen score type.

        Calibration and prediction both use this, so p-values compare like with like.
        """
        if self.score_type in ('membership', 'association'):
            # 1 - the strongest association degree among the rules of the class,
            # which is what predict_membership_class returns per class.
            return 1 - self.clf.predict_membership_class(X)
        if self.score_type == 'entropy':
            # Entropy of the class probabilities, the same for every candidate class.
            probs = np.clip(self.clf.predict_proba(X), 1e-10, 1)  # Avoid log(0)
            entropy = -np.sum(probs * np.log(probs), axis=1)
            max_entropy = np.log(self.clf.nclasses_)
            entropy = entropy / max_entropy if max_entropy > 0 else entropy
            return np.repeat(entropy[:, None], self.clf.nclasses_, axis=1)
        raise ValueError(f"Unknown score_type: {self.score_type}")

    def _compute_nonconformity_scores(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Nonconformity of each calibration sample for its true class index."""
        y = np.asarray(y).astype(int)
        return self._class_nonconformity(X)[np.arange(len(y)), y]

    def _compute_p_value(self, score: float, class_idx: int) -> float:
        """
        Compute conformal p-value for a given score and class.

        Uses the formula: (#{s_i >= s} + 1) / (n + 1)
        where s_i are calibration scores and s is the test score.
        """
        if class_idx not in self._calibration_scores:
            return 0.0

        # Only classes present in the calibration set are stored, so they have scores.
        cal_scores = self._calibration_scores[class_idx]

        # P-value = proportion of calibration scores >= test score
        # Adding +1 to numerator and denominator for finite sample correction
        return (np.sum(cal_scores >= score) + 1) / (len(cal_scores) + 1)

    def _class_p_values(self, nonconformity: np.ndarray, n_classes: int, alpha):
        """
        The conformal p-value of every sample for every class, as one ``(n_samples, n_classes)`` matrix, with the
        classes that have no calibration scores (their p-value is 0.0) as a second, boolean, entry.

        Each entry is the number :meth:`_compute_p_value` gives for that sample and class. Returns None when
        that cannot be guaranteed (a subclass that changes how a p-value, a label or the scores are made, scores
        that are not float64 arrays, an ``alpha`` that is not a plain number), and the callers then loop over the
        samples and classes as :meth:`_compute_p_value` does.
        """
        if isinstance(nonconformity, np.ndarray) and len(nonconformity) < _LOOP_BELOW_SAMPLES:
            return None
        cls = type(self)
        if (vars(self).keys() & {'_compute_p_value', '_class_label', '_class_nonconformity'}
                or cls._compute_p_value is not ConformalFuzzyClassifier._compute_p_value
                or cls._class_label is not ConformalFuzzyClassifier._class_label
                or not isinstance(alpha, (int, float, np.integer, np.floating))):
            return None
        table = self._calibration_scores
        if (not isinstance(table, dict) or not isinstance(nonconformity, np.ndarray) or nonconformity.dtype != np.float64
                or nonconformity.ndim != 2 or nonconformity.shape[1] < n_classes):
            return None

        p_values = np.zeros((nonconformity.shape[0], n_classes))
        absent = np.zeros(n_classes, dtype=bool)
        for c in range(n_classes):
            if c not in table:
                absent[c] = True  # no calibration scores for the class: its p-value is 0.0
                continue
            cal_scores = table[c]
            if not (isinstance(cal_scores, np.ndarray) and cal_scores.dtype == np.float64 and cal_scores.ndim == 1
                    and len(cal_scores) > 0):
                return None
            # (#{s_i >= s} + 1) / (n + 1)
            p_values[:, c] = (_count_scores(cal_scores, nonconformity[:, c], at_least=True) + 1) / (len(cal_scores) + 1)
        return p_values, absent

    def _explain_with_rules(self, X, alpha, rule_scores, rule_consequents, nonconformity):
        """
        The result of :meth:`predict_set_with_rules` for all the samples at once, or None when the per-sample loop
        must be used (the conditions of :meth:`_class_p_values`, scores that are not a float64 matrix with a
        column per rule, consequents that are not class indexes, calibration scores that are not float64 arrays).

        The p-values come from :meth:`_class_p_values`, the confidence of a rule from the count of its calibration
        scores ``<=`` each firing strength, and the dicts are built only for the (sample, rule) pairs that fire
        in a class of the prediction set.
        """
        n_samples = X.shape[0]
        n_classes = self.clf.nclasses_
        p_values = self._class_p_values(nonconformity, n_classes, alpha)
        n_rules = len(rule_consequents)
        consequents = np.asarray(rule_consequents)
        calibration = self._rule_calibration
        if (p_values is None or p_values[0].shape[0] != n_samples
                or '_get_rule_confidence' in vars(self)
                or type(self)._get_rule_confidence is not ConformalFuzzyClassifier._get_rule_confidence
                or not isinstance(rule_scores, np.ndarray) or rule_scores.dtype != np.float64
                or rule_scores.shape != (n_samples, n_rules)
                or (n_rules > 0 and consequents.dtype.kind not in 'iu')
                or not (calibration is None or isinstance(calibration, dict))):
            return None
        for cal_scores in ([] if calibration is None else calibration.values()):
            if not (isinstance(cal_scores, np.ndarray) and cal_scores.dtype == np.float64 and cal_scores.ndim == 1
                    and len(cal_scores) > 0):
                return None

        p_matrix, absent = p_values
        accepted = p_matrix > alpha
        labels = {}

        def label(c):
            if c not in labels:
                labels[c] = self._class_label(c)
            return labels[c]

        results = []
        class_labels = [label(c) for c in range(n_classes)] if n_samples > 0 else []
        columns = [[0.0] * n_samples if absent[c] else list(p_matrix[:, c]) for c in range(n_classes)]
        for i in range(n_samples):
            result = {'prediction_set': set(), 'rule_contributions': [], 'class_p_values': {}}
            for c in range(n_classes):
                result['class_p_values'][class_labels[c]] = columns[c][i]
            results.append(result)
        for i, c in zip(*(index.tolist() for index in np.nonzero(accepted))):
            results[i]['prediction_set'].add(class_labels[c])

        # The rules that fire in a class of the prediction set, as (sample, rule) pairs of the matrix.
        in_set = np.zeros((n_samples, n_rules), dtype=bool)
        if n_rules > 0:
            valid = (consequents >= 0) & (consequents < n_classes)
            in_set[:, valid] = accepted[:, consequents[valid]]
        fires = in_set & (rule_scores > 0)
        for rule_idx in range(n_rules):
            rows = np.nonzero(fires[:, rule_idx])[0]
            if len(rows) == 0:
                continue
            strengths = rule_scores[rows, rule_idx]
            if calibration is None or rule_idx not in calibration:
                confidences = [0.0] * len(rows)
            else:
                cal_scores = calibration[rule_idx]
                confidences = (_count_scores(cal_scores, strengths, at_least=False) / len(cal_scores)).tolist()
            rule_class = label(consequents[rule_idx])
            for i, strength, confidence in zip(rows.tolist(), strengths.tolist(), confidences):
                results[i]['rule_contributions'].append({
                    'rule_index': rule_idx,
                    'class': rule_class,
                    'firing_strength': strength,
                    'rule_confidence': confidence
                })

        # Sort by firing strength (highest first)
        for result in results:
            result['rule_contributions'].sort(key=lambda x: x['firing_strength'], reverse=True)
        return results

    def _calibrate_rules(self, X_cal: np.ndarray, y_cal: np.ndarray):
        """Calibrate per-rule thresholds for rule-wise conformal prediction."""
        rule_scores = self.clf.predict_proba_rules(X_cal, truth_degrees=False)
        consequents = self.clf.rule_base.get_consequents()
        n_rules = len(consequents)

        self._rule_calibration = {}
        class_masks = {}  # one mask per class, not one per rule
        for rule_idx in range(n_rules):
            rule_class = consequents[rule_idx]
            # Get scores for samples where this rule's class is correct
            if rule_class not in class_masks:
                class_masks[rule_class] = y_cal == rule_class
            correct_mask = class_masks[rule_class]
            if np.sum(correct_mask) > 0:
                self._rule_calibration[rule_idx] = rule_scores[correct_mask, rule_idx]

    def _get_rule_confidence(self, rule_idx: int, score: float) -> float:
        """Get confidence for a rule firing at given strength."""
        if self._rule_calibration is None or rule_idx not in self._rule_calibration:
            return 0.0
        # Only rules whose class appears in the calibration set are stored.
        cal_scores = self._rule_calibration[rule_idx]
        # Confidence = proportion of calibration scores <= current score
        return float(np.sum(cal_scores <= score) / len(cal_scores))

    def _split_calibration(self, X, y, cal_size):
        """Split data into training and calibration sets (stratified)."""
        from sklearn.model_selection import train_test_split
        return train_test_split(X, y, test_size=cal_size, stratify=y, random_state=42)

    def get_calibration_info(self) -> Dict:
        """
        Return calibration statistics for inspection.

        Returns:
            info (dict):
                Dictionary containing:
                - 'n_calibration_samples': total calibration samples
                - 'samples_per_class': dict of samples per class
                - 'score_type': the nonconformity score type used
                - 'n_rules_calibrated': number of rules with calibration data

        Examples:
            >>> info = conf_clf.get_calibration_info()
            >>> print(f"Calibrated with {info['n_calibration_samples']} samples")
            >>> print(f"Score type: {info['score_type']}")
        """
        if not self._calibrated:
            return {}

        return {
            'n_calibration_samples': sum(len(v) for v in self._calibration_scores.values()),
            'samples_per_class': {self._class_label(k): len(v) for k, v in self._calibration_scores.items()},
            'score_type': self.score_type,
            'n_rules_calibrated': len(self._rule_calibration) if self._rule_calibration else 0
        }

    # Delegate common properties to wrapped classifier
    @property
    def rule_base(self):
        """The underlying rule base from the fuzzy classifier."""
        return self.clf.rule_base

    @property
    def nclasses_(self):
        """Number of classes."""
        return self.clf.nclasses_

    def print_rules(self, return_rules: bool = False, bootstrap_results: bool = False):
        """Print or return the rules from the underlying classifier."""
        return self.clf.print_rules(return_rules=return_rules,
                                    bootstrap_results=bootstrap_results)


def evaluate_conformal_coverage(conf_clf: ConformalFuzzyClassifier,
                                 X_test: np.ndarray, y_test: np.ndarray,
                                 alpha: float = 0.1) -> Dict:
    """
    Evaluate conformal prediction coverage and efficiency.

    Computes metrics to assess the quality of conformal predictions,
    including whether the coverage guarantee is satisfied and how
    informative the prediction sets are.

    Args:
        conf_clf (ConformalFuzzyClassifier):
            A calibrated conformal classifier
        X_test (array-like of shape (n_samples, n_features)):
            Test samples
        y_test (array-like of shape (n_samples,)):
            True labels for test samples
        alpha (float, default=0.1):
            Significance level used for prediction sets

    Returns:
        metrics (dict):
            Dictionary containing:
            - 'coverage': Empirical coverage (should be >= 1-alpha)
            - 'expected_coverage': The target coverage (1-alpha)
            - 'avg_set_size': Average prediction set size
            - 'efficiency': 1 / avg_set_size (higher is better)
            - 'empty_sets': Proportion of empty prediction sets
            - 'singleton_sets': Proportion of single-class sets
            - 'coverage_by_class': Per-class coverage rates

    Examples:
        >>> metrics = evaluate_conformal_coverage(conf_clf, X_test, y_test, alpha=0.1)
        >>> print(f"Coverage: {metrics['coverage']:.3f} (expected: {metrics['expected_coverage']:.3f})")
        >>> print(f"Average set size: {metrics['avg_set_size']:.2f}")
        >>> print(f"Singleton rate: {metrics['singleton_sets']:.2%}")

        >>> # Check coverage guarantee
        >>> if metrics['coverage'] >= metrics['expected_coverage'] - 0.05:
        ...     print("Coverage guarantee approximately satisfied")
    """
    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test)

    pred_sets = conf_clf.predict_set(X_test, alpha=alpha)

    # Coverage: proportion where true class is in prediction set
    coverage = np.mean([y_test[i] in pred_sets[i] for i in range(len(y_test))])

    # Average set size
    set_sizes = [len(s) for s in pred_sets]
    avg_size = np.mean(set_sizes)

    # Efficiency metrics
    empty = np.mean([len(s) == 0 for s in pred_sets])
    singleton = np.mean([len(s) == 1 for s in pred_sets])

    # Per-class coverage
    coverage_by_class = {}
    for c in np.unique(y_test):
        mask = y_test == c
        class_coverage = np.mean([y_test[i] in pred_sets[i] for i in np.where(mask)[0]])
        coverage_by_class[c.item() if hasattr(c, 'item') else c] = class_coverage

    return {
        'coverage': coverage,
        'expected_coverage': 1 - alpha,
        'avg_set_size': avg_size,
        'efficiency': 1 / avg_size if avg_size > 0 else 0,
        'empty_sets': empty,
        'singleton_sets': singleton,
        'coverage_by_class': coverage_by_class
    }

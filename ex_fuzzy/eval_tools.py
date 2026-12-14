"""
Evaluation Tools for Fuzzy Rule-Based Models

This module provides comprehensive evaluation and analysis tools for fuzzy classification
models. It includes performance metrics, statistical analysis, fuzzy-partition
visualization, and model interpretation tools specifically designed for fuzzy
rule-based systems.

Main Components:
    - FuzzyEvaluator: Core evaluation class for fuzzy models
    - Performance metrics: Accuracy, F1-score, precision, recall, and fuzzy-specific metrics
    - Statistical analysis: Bootstrap confidence intervals and significance testing
    - Rule analysis: Rule importance, coverage, and interpretability metrics
    - Visualization integration: Hooks for fuzzy-partition plotting

Key Features:
    - Scikit-learn compatible metric evaluation
    - Fuzzy-specific evaluation measures (rule coverage, dominance scores)
    - Bootstrap statistical analysis for robust performance assessment
    - Integration with visualization tools for fuzzy partitions
    - Support for multi-class and imbalanced dataset evaluation
    - Comprehensive reporting with statistical significance

The module is designed to provide both quick evaluation capabilities and in-depth
analysis tools for understanding fuzzy model behavior and performance characteristics.
"""
import numpy as np
import pandas as pd
import sklearn.metrics as metrics

from . import evolutionary_fit as evf


def _label_indexes(unique_classes, y_true: np.array) -> np.array:
    """
    The position in ``unique_classes`` of the text of each label of ``y_true`` (a ValueError for a label that is not there).

    The names are searched in a dict when they are all plain strings; any other case, and a missing label, go through
    ``list.index``, which is what gives the error.
    """
    if not isinstance(unique_classes, (list, tuple, np.ndarray)):  # an iterator would be used up by the first label
        return np.array([list(unique_classes).index(str(y)) for y in y_true])
    names = None
    positions = None
    indexes = []
    for label in y_true:
        if names is None:
            names = list(unique_classes)
            if all(type(name) in (str, np.str_) for name in names):
                positions = {}
                for ix, name in enumerate(names):
                    positions.setdefault(name, ix)  # the first of equal names, as list.index finds it
        text = str(label)
        indexes.append(positions[text] if positions is not None and text in positions else names.index(text))
    return np.array(indexes)


def eval_fuzzy_model(fl_classifier: evf.BaseFuzzyRulesClassifier, X_train:np.array, y_train:np.array, X_test:np.array, y_test:np.array, plot_rules=False,print_rules:bool=True, plot_partitions:bool=False, return_rules:bool=True, bootstrap_results_print:bool=True) -> str:
    """
    Comprehensive evaluation of a fitted fuzzy rule-based classifier.
    
    This function provides a complete evaluation workflow for fuzzy classifiers including
    performance metrics, rule analysis, visualization options, and statistical testing.
    It serves as a convenient wrapper around the FuzzyEvaluator class.
    
    Args:
        fl_classifier (evf.BaseFuzzyRulesClassifier): Fitted fuzzy rule-based classifier
        X_train (np.array): Training feature data used for model fitting
        y_train (np.array): Training target labels used for model fitting  
        X_test (np.array): Test feature data for evaluation
        y_test (np.array): Test target labels for evaluation
        plot_rules (bool, optional): Deprecated compatibility argument; ignored.
        print_rules (bool, optional): Whether to print rule text representations. Defaults to True.
        plot_partitions (bool, optional): Whether to plot fuzzy variable partitions. Defaults to False.
        return_rules (bool, optional): Whether to include rule text in return string. Defaults to True.
        bootstrap_results_print (bool, optional): Whether to perform bootstrap statistical analysis. Defaults to True.
        
    Returns:
        str: Comprehensive evaluation report containing performance metrics, rule analysis,
            and statistical results formatted as a readable text report.
            
    Example:
        >>> classifier = BaseFuzzyRulesClassifier()
        >>> classifier.fit(X_train, y_train)
        >>> report = eval_fuzzy_model(classifier, X_train, y_train, X_test, y_test)
        >>> print(report)
        
    Note:
        This function creates a FuzzyEvaluator instance internally and calls its
        eval_fuzzy_model method. For more control over the evaluation process,
        consider using FuzzyEvaluator directly.
    """
    fuzzy_evaluator = FuzzyEvaluator(fl_classifier)
    res = fuzzy_evaluator.eval_fuzzy_model(X_train, y_train, X_test, y_test, 
                      plot_rules=plot_rules, print_rules=print_rules, plot_partitions=plot_partitions, return_rules=return_rules, bootstrap_results_print=bootstrap_results_print)
    

    return res

class FuzzyEvaluator():
    """
    Comprehensive evaluation and analysis tool for fuzzy rule-based classifiers.
    
    This class provides a complete suite of evaluation methods for fuzzy classification
    models, including performance metrics, rule analysis, statistical testing, and
    visualization capabilities. It is designed to work with fuzzy classifiers that
    follow the BaseFuzzyRulesClassifier interface.
    
    Attributes:
        fl_classifier (evf.BaseFuzzyRulesClassifier): The fuzzy classifier to evaluate
        
    Example:
        >>> evaluator = FuzzyEvaluator(trained_classifier)
        >>> predictions = evaluator.predict(X_test)
        >>> accuracy = evaluator.get_metric('accuracy_score', X_test, y_test)
        >>> report = evaluator.eval_fuzzy_model(X_train, y_train, X_test, y_test)
        
    Note:
        The FuzzyEvaluator assumes the classifier has been fitted before evaluation.
        It provides both individual metric computation and comprehensive evaluation reports.
    """
    def __init__(self,fl_classifier: evf.BaseFuzzyRulesClassifier):
        """
        Initialize the FuzzyEvaluator with a fitted fuzzy classifier.
        
        Args:
            fl_classifier (evf.BaseFuzzyRulesClassifier): A fitted fuzzy rule-based
                classifier that implements the standard fit/predict interface.
        """
        self.fl_classifier = fl_classifier


    
    def predict(self, X: np.array) -> np.array:
        """
        Generate predictions for input data using the wrapped fuzzy classifier.
        
        This method provides a unified interface for prediction that can be used
        with scikit-learn evaluation metrics and other analysis tools.
        
        Args:
            X (np.array): Feature data for prediction with shape (n_samples, n_features)
        
        Returns:
            np.array: Predicted class labels with shape (n_samples,)
        """
        return self.fl_classifier.predict(X)
    

    def get_metric(self, metric: str, X_true: np.array, y_true: np.array, **kwargs) -> float:
        """
        Compute a specific classification metric for the fuzzy model.
        
        This method provides a unified interface for computing various scikit-learn
        classification metrics on the fuzzy model predictions. It handles class
        label conversion and error handling for unsupported metrics.
        
        Args:
            metric (str): Name of the sklearn.metrics function to compute (e.g., 'accuracy_score', 'f1_score')
            X_true (np.array): Feature data for prediction
            y_true (np.array): True class labels
            **kwargs: Additional arguments for the specific metric function
            
        Returns:
            float: The computed metric value

        Raises:
            ValueError: If sklearn.metrics has no function with that name
            TypeError: If the keyword arguments do not fit the metric function
            
        Example:
            >>> evaluator = FuzzyEvaluator(classifier)
            >>> accuracy = evaluator.get_metric('accuracy_score', X_test, y_test)
            >>> f1 = evaluator.get_metric('f1_score', X_test, y_test, average='weighted')
            
        Note:
            A fitted classifier predicts the labels it was trained on. When the
            classifier predicts class indexes instead (for example, one built from
            precomputed rules), named labels are converted to those indexes using
            the classifier's classes_names attribute.
        """
        # Get y predictions
        y_pred = np.asarray(self.predict(X_true))
        return self._metric_from_predictions(metric, y_pred, y_true, **kwargs)


    def _metric_from_predictions(self, metric: str, y_pred: np.array, y_true: np.array, **kwargs) -> float:
        """What :meth:`get_metric` computes once the predictions ``y_pred`` (an array) are known."""
        y_true = np.array(y_true)
        if y_true.dtype.kind in 'OUS' and y_pred.dtype.kind not in 'OUS':
            y_true = _label_indexes(self.fl_classifier.classes_names, y_true)

        try:
            metric_function = getattr(metrics, metric)
        except AttributeError:
            raise ValueError(f"Metric '{metric}' not found in sklearn.metrics.") from None
        return metric_function(y_true, y_pred, **kwargs)


    def _shares_predictions(self) -> bool:
        """Whether the report may predict each split once: the evaluator's own ``predict`` and ``get_metric`` are in use."""
        cls = type(self)
        return (cls.predict is FuzzyEvaluator.predict and cls.get_metric is FuzzyEvaluator.get_metric
                and cls._metric_from_predictions is FuzzyEvaluator._metric_from_predictions
                and not vars(self).keys() & {'predict', 'get_metric', '_metric_from_predictions'})

        
    def eval_fuzzy_model(self, X_train: np.array, y_train: np.array, X_test: np.array, y_test: np.array, 
                         plot_rules=True, print_rules=True, plot_partitions=True, 
                         return_rules=False, print_accuracy=True, print_matthew=True, export_path: str = None, bootstrap_results_print: bool = True) -> None:
        """
        Comprehensive evaluation of the fuzzy rule-based model.
        
        This method provides a complete evaluation workflow including performance metrics,
        rule reporting, partition plotting, and statistical analysis. It combines
        multiple evaluation aspects into a single convenient interface.
        
        Args:
            X_train (np.array): Training feature data
            y_train (np.array): Training target labels
            X_test (np.array): Test feature data
            y_test (np.array): Test target labels
            plot_rules (bool, optional): Deprecated compatibility argument; ignored.
            print_rules (bool, optional): Whether to print rule text representations. Defaults to True.
            plot_partitions (bool, optional): Whether to plot fuzzy variable partitions. Defaults to True.
            return_rules (bool, optional): Whether to return rule text in output. Defaults to False.
            print_accuracy (bool, optional): Whether to print accuracy metrics. Defaults to True.
            print_matthew (bool, optional): Whether to print Matthews correlation coefficient. Defaults to True.
            export_path (str, optional): Deprecated compatibility argument; ignored.
            bootstrap_results_print (bool, optional): Whether to perform bootstrap statistical analysis. Defaults to True.
            
        Returns:
            str or None: Rule text representation if return_rules=True, otherwise None
            
        Example:
            >>> evaluator = FuzzyEvaluator(classifier)
            >>> report = evaluator.eval_fuzzy_model(X_train, y_train, X_test, y_test,
            ...                                     print_rules=True)
            
        Note:
            This method handles string class labels automatically and provides
            comprehensive output including performance metrics and rule analysis.
        """
        # get_metric compares the labels as the classifier predicts them. Each split is predicted the first time a
        # metric asks for it, in the order the report prints, and the predictions serve the other metric too.
        shared = self._shares_predictions()
        predictions = {}

        def get_metric(metric, split, X, y):
            if not shared:
                return self.get_metric(metric, X, y)
            if split not in predictions:
                predictions[split] = np.asarray(self.predict(X))
            return self._metric_from_predictions(metric, predictions[split], y)

        if print_accuracy:
            print('------------')
            print('ACCURACY')
            print('Train performance: ' +
                  str(get_metric('accuracy_score', 'train', X_train, y_train)))
            print('Test performance: ' +
                  str(get_metric('accuracy_score', 'test', X_test, y_test)))
            print('------------')

        if print_matthew:
            print('MATTHEW CORRCOEF')
            print('Train performance: ' +
                  str(get_metric('matthews_corrcoef', 'train', X_train, y_train))
                  )
            print('Test performance: ' +
                  str(get_metric('matthews_corrcoef', 'test', X_test, y_test))
                  )
            print('------------')

        if print_rules or return_rules:
            res = self.fl_classifier.print_rules(True, bootstrap_results=bootstrap_results_print)

            if print_rules:
                print(res)

        if plot_partitions:
            self.fl_classifier.plot_fuzzy_variables()

        if return_rules:
            return res

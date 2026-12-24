"""Learners of the equal-time protocol that come from the FRRnew repository (``experiments/parity/methods.py``).

Four standard references (random forest, XGBoost, LightGBM, CatBoost) and the rule, tree and neuro-fuzzy learners of
the FRRnew comparison (CORELS, RRL, RL-Net, NeuRules, DR-Net, GradTree, KANFIS, FURIA, Fuzzy-UCS) run here through
FRRnew's own adapters, so that their configuration on CC18 and here is the same code. The search spaces are FRRnew's
(``methods.space``, written out below as ``equal_time`` dimensions); configuration 0 is FRRnew's ``DEFAULTS`` entry,
that is the package's defaults (random forest: 300 trees). The checkout is found through ``FRRNEW_ROOT`` and appended
to ``sys.path`` (never prepended, so it shadows nothing of this repository).

Differences from FRRnew's harness, by design of this one: the learners see this harness's preprocessing (integer codes
for categories, as every learner here) standardized on the fitting part, not FRRnew's one-hot columns; and they are
scored on TabArena's metric from their probabilities, or from 0/1 probabilities of their labels when they have none
(``class_probabilities``). None of them has an exact rule form, so their size is the rule count FRRnew's
``methods.n_rules`` gives (null for the black boxes) and they have no rule report, evidence or stability.
"""
from __future__ import annotations

import os
import sys

import numpy as np

import equal_time as et

#: Where the FRRnew checkout is: ``FRRNEW_ROOT``, else beside this repository.
FRRNEW_ROOT = os.environ.get('FRRNEW_ROOT') or os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), 'FRRnew')

_B = et.Choice((False, True))  # class weights, a choice wherever FRRnew gives one
_LR = et.Real(1e-3, 0.3, log=True)

#: name -> (FRRnew name, label, family, required package, space). Ranges: FRRnew ``methods.space``.
SPECS = {
    'sklearn-forest': ('RF', 'Random forest', 'black-box', 'sklearn', dict(
        max_features=et.Choice(('sqrt', 'log2', 0.25, 0.5, 0.75, 1.0)), min_samples_leaf=et.Int(1, 50, log=True),
        max_depth=et.Int(2, 32, log=True), balanced=_B)),
    'xgboost': ('XGBoost', 'XGBoost', 'black-box', 'xgboost', dict(
        n_estimators=et.Int(100, 1000, log=True), max_depth=et.Int(2, 10), learning_rate=_LR,
        subsample=et.Real(0.5, 1.0), colsample_bytree=et.Real(0.5, 1.0), min_child_weight=et.Real(0.1, 10, log=True),
        reg_lambda=et.Real(1e-3, 10, log=True), balanced=_B)),
    'lightgbm': ('LightGBM', 'LightGBM', 'black-box', 'lightgbm', dict(
        n_estimators=et.Int(100, 1000, log=True), num_leaves=et.Int(8, 128, log=True), learning_rate=_LR,
        subsample=et.Real(0.5, 1.0), colsample_bytree=et.Real(0.5, 1.0), min_child_samples=et.Int(5, 100, log=True),
        reg_lambda=et.Real(1e-3, 10, log=True), balanced=_B)),
    'catboost': ('CatBoost', 'CatBoost', 'black-box', 'catboost', dict(
        iterations=et.Int(100, 1000, log=True), depth=et.Int(3, 8), learning_rate=_LR,
        l2_leaf_reg=et.Real(1, 10, log=True), balanced=_B)),
    'corels': ('CORELS', 'CORELS', 'interpretable', 'corels', dict(
        c=et.Real(1e-4, 0.05, log=True), max_card=et.Int(1, 3), bins=et.Int(3, 9),
        min_support=et.Real(0.005, 0.1, log=True))),
    'rrl': ('RRL', 'RRL', 'interpretable', 'torch', dict(
        hidden_width=et.Choice((32, 64, 128, 256)), learning_rate=et.Real(5e-4, 2e-2, log=True),
        weight_decay=et.Real(1e-6, 1e-2, log=True), binarization_nodes=et.Int(3, 10))),
    'rl-net': ('RL-Net', 'RL-Net', 'interpretable', 'torch', dict(
        n_rules=et.Int(10, 50, log=True), n_bins=et.Int(5, 15), learning_rate=et.Real(1e-3, 5e-2, log=True),
        lambda_and=et.Real(1e-5, 1e-2, log=True), l2_lambda=et.Real(1e-6, 1e-2, log=True))),
    'neurules': ('NeuRules', 'NeuRules', 'interpretable', 'torch', dict(
        n_rules=et.Int(5, 30), learning_rate=et.Real(1e-3, 5e-2, log=True), min_support=et.Real(0.05, 0.3),
        coverage_weight=et.Real(0.1, 1.0))),
    'dr-net': ('DR-Net', 'DR-Net', 'interpretable', 'torch', dict(
        rules=et.Int(20, 100, log=True), lr=et.Real(1e-3, 3e-2, log=True), and_lam=et.Real(1e-4, 1e-1, log=True),
        bins=et.Int(5, 15))),
    'gradtree': ('GradTree', 'GradTree', 'interpretable', 'torch', dict(
        depth=et.Int(3, 8), lr_index=et.Real(1e-3, 0.1, log=True), lr_values=et.Real(1e-3, 0.1, log=True),
        lr_leaf=et.Real(1e-3, 0.1, log=True))),
    'kanfis': ('KANFIS', 'KANFIS', 'interpretable', 'torch', dict(
        variant=et.Choice(('it1', 'it2')), membership=et.Choice(('gaussian', 'bell', 'sigmoid')),
        n_rules=et.Int(4, 32, log=True), n_memberships=et.Int(2, 5), n_layers=et.Choice((1, 2)),
        learning_rate=et.Real(1e-4, 1e-2, log=True), batch_size=et.Choice((32, 64, 128, 256)),
        max_epochs=et.Choice((100, 300)), weight_decay=et.Real(1e-5, 1e-1, log=True),
        initial_width=et.Choice((0.127, 1.0)), lambda_sparse=et.Real(1e-4, 1e-1, log=True),
        lambda_distinct=et.Real(1e-4, 1e-1, log=True))),
    # FURIA has no setting to search in FRRnew's reimplementation: every configuration is its default.
    'furia': ('FURIA', 'FURIA', 'interpretable', 'wittgenstein', {}),
    'fuzzy-ucs': ('FuzzyUCS', 'Fuzzy-UCS', 'interpretable', 'sklearn', dict(
        population_size=et.Choice((500, 1000, 2000)), wildcard_probability=et.Real(0.2, 0.6),
        fitness_exponent=et.Choice((1.0, 5.0, 10.0)))),
}


def _frrnew():
    """FRRnew's ``experiments.parity.methods``, importing its checkout once."""
    if not os.path.isdir(os.path.join(FRRNEW_ROOT, 'experiments', 'parity')):
        raise RuntimeError(f'FRRnew checkout not found at {FRRNEW_ROOT}: set FRRNEW_ROOT.')
    for path in (FRRNEW_ROOT, os.path.join(FRRNEW_ROOT, 'gradient_fls')):
        if path not in sys.path:
            sys.path.append(path)
    from experiments.parity import methods
    return methods


def _make(frr_name: str, params: dict, seed: int, n_classes: int):
    if frr_name == 'FURIA':
        from baselines.furia import FURIA
        return FURIA(random_state=seed)
    if frr_name == 'FuzzyUCS':
        from baselines.fuzzy_ucs import FuzzyUCSDS
        return FuzzyUCSDS(random_state=seed, **params)
    return _frrnew().build(frr_name, params, seed, n_classes)


#: Learners fitted in a forked child. CORELS searches inside one C call, which the harness's SIGALRM cutoff cannot
#: interrupt (fits of more than 17 hours on hiva_agnostic), and it can crash the process (segmentation fault on
#: Bioresponse). In a child the cutoff fires in the parent, which kills the child; a crash fails one configuration.
IN_CHILD = frozenset({'CORELS'})


def _fit_in_child(fit):
    """``fit()`` in a forked child; its result, unpickled. The child is killed if the parent leaves early (the
    cutoff's :class:`equal_time.FitCut`, raised while the parent waits). cloudpickle, because FRRnew's CORELS adapter
    keeps local functions."""
    import pickle

    import cloudpickle
    import signal as _signal
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: fit, send the pickled model (or the error), and leave without cleanup
        os.close(read)
        code = 0
        try:
            _signal.setitimer(_signal.ITIMER_REAL, 0)
            _signal.signal(_signal.SIGALRM, _signal.SIG_DFL)
            try:
                payload = cloudpickle.dumps(('ok', fit()))
            except BaseException as error:
                payload, code = cloudpickle.dumps(('error', f'{type(error).__name__}: {error}')), 1
            with os.fdopen(write, 'wb') as pipe:
                pipe.write(payload)
        finally:
            os._exit(code)
    os.close(write)
    try:
        with os.fdopen(read, 'rb') as pipe:
            payload = pipe.read()
        _, status = os.waitpid(pid, 0)
        pid = None
    finally:
        if pid is not None:
            try:
                os.kill(pid, _signal.SIGKILL)
                os.waitpid(pid, 0)
            except OSError:
                pass
    if not payload:
        raise RuntimeError(f'the fit in the child process died (wait status {status})')
    kind, value = pickle.loads(payload)
    if kind != 'ok':
        raise RuntimeError(f'the fit in the child process failed: {value}')
    return value


class FrrnewLearner:
    """One FRRnew learner on standardized inputs, with labels and probabilities over ``0..n_classes - 1``."""

    def __init__(self, frr_name: str, params: dict, seed: int, n_classes: int):
        self.frr_name, self.params, self.seed, self.n_classes = frr_name, dict(params), int(seed), int(n_classes)
        if frr_name == 'KANFIS' and self.params.get('variant') == 'it2':
            # FRRnew draws the membership kind only for IT1 (methods.space); IT2 is Gaussian by definition.
            self.params.pop('membership', None)
        self.classes_ = np.arange(self.n_classes)

    def fit(self, X, y):
        from sklearn.preprocessing import StandardScaler
        _frrnew()
        X = np.asarray(X, dtype=np.float64)
        self.scaler_ = StandardScaler().fit(X)
        Z, y = self.scaler_.transform(X), np.asarray(y).astype(int)
        if self.frr_name in IN_CHILD:
            self.model_ = _fit_in_child(lambda: _make(self.frr_name, self.params, self.seed, self.n_classes).fit(Z, y))
        else:
            self.model_ = _make(self.frr_name, self.params, self.seed, self.n_classes)
            self.model_.fit(Z, y)
        return self

    def _x(self, X):
        return self.scaler_.transform(np.asarray(X, dtype=np.float64))

    def predict(self, X):
        return np.asarray(self.model_.predict(self._x(X))).reshape(-1).astype(int)

    def predict_proba(self, X):
        Z = self._x(X)
        if self.frr_name in ('FURIA', 'FuzzyUCS'):
            P = np.asarray(self.model_.predict_proba(Z), dtype=float)
            out = np.zeros((len(Z), self.n_classes))
            classes = np.asarray(getattr(self.model_, 'classes_', np.arange(P.shape[1]))).astype(int)
            out[:, classes] = P
            return out
        P, _own = _frrnew().probabilities(self.model_, Z, self.n_classes)
        return P

    def n_rules(self) -> float:
        if self.frr_name == 'FURIA':
            return float(getattr(self.model_, 'complexity_', np.nan))
        if self.frr_name == 'FuzzyUCS':
            return float(getattr(self.model_, 'complexity_', np.nan))
        return float(_frrnew().n_rules(self.frr_name, self.model_))


def builder(frr_name: str):
    def build(config: dict, seed: int, n_classes: int, y_train, time_limit=None, anytime: bool = False) -> tuple:
        return FrrnewLearner(frr_name, config, seed, n_classes), {}
    return build


def size(model: FrrnewLearner) -> dict:
    """Rules as FRRnew counts them (``methods.n_rules``); null for the black boxes. No exact rule form."""
    from benchmark_tabarena import SIZE_KEYS
    count = model.n_rules()
    record = dict({key: None for key in SIZE_KEYS}, source='frrnew-methods.n_rules',
                  reason='no exact rule form here: only the rule count of FRRnew experiments/parity/methods.n_rules',
                  extra=dict(frrnew_method=model.frr_name))
    if np.isfinite(count):
        record['n_rules'] = int(count)
    return record


def learners(SearchedLearner) -> list:
    """The :class:`benchmark_tabarena.SearchedLearner` of every entry of :data:`SPECS`."""
    source = ("FRRnew experiments/parity/methods.py: its adapter, its search space (methods.space) and its default "
              "(methods.DEFAULTS, the package's own; random forest 300 trees)")
    return [SearchedLearner(name, label, family, builder(frr), size, {}, space, source, requires=package)
            for name, (frr, label, family, package, space) in SPECS.items()]

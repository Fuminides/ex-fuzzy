"""Ex-Fuzzy's learners on OpenML-CC18 under FRRnew's parity protocol, so they pair with its rows of every other method.

FRRnew (``experiments/parity/run.py``, checkout at ``FRRNEW_ROOT``) runs 42 tabular CC18 datasets on its own folds
(5 stratified folds, seeds 33-35, ``reference_baselines.fold_arrays``: training-only imputation and scaling,
categoricals one-hot), at the method's default and tuned (Optuna TPE, 30 configurations or ``--tune_timeout`` seconds
per fold, macro-F1 on a stratified 80/20 split of the training fold, the best refit on the whole fold). Its rows of
XGBoost, LightGBM, CatBoost, random forest, EBM, logistic regression and the rule learners are there already. This
script registers the five Ex-Fuzzy learners of the equal-time protocol in FRRnew's ``methods`` module and calls its
``run.py`` unchanged, so folds, tuning, scores and the row format are FRRnew's own:

- defaults and search spaces are those of ``benchmark_tabarena.EQUAL_TIME_REGISTRY``; the genetic learner searches
  with the KEEL budget (100 generations, patience 25), with no time limit, as every other method here;
- rows go to ``PARITY_OUT/rows/<method>_<mode>_<dataset>_seed<S>.csv`` (default ``benchmarks/results/cc18-parity``),
  not into FRRnew's ``results/parity``, which stays as it is.

    python benchmarks/cc18_parity.py manifest                        # PARITY_OUT/jobs/exfuzzy.txt
    python benchmarks/cc18_parity.py one --method exfuzzy-ferl-deep --mode default --dataset diabetes --seed 33
    python benchmarks/cc18_parity.py line --file PARITY_OUT/jobs/exfuzzy.txt --index 7
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for folder in (os.path.dirname(HERE), HERE):
    if folder not in sys.path:
        sys.path.insert(0, folder)
os.environ.setdefault('PARITY_OUT', os.path.join(HERE, 'results', 'cc18-parity'))

import numpy as np  # noqa: E402

import equal_time as et  # noqa: E402
import external_learners  # noqa: E402

#: The Ex-Fuzzy learners run on CC18: those of the equal-time table.
METHODS = ('exfuzzy-ga', 'exfuzzy-frc-additive', 'exfuzzy-frc-sufficient', 'exfuzzy-ferl', 'exfuzzy-ferl-deep')


def _suggest(trial, key, dimension):
    if isinstance(dimension, et.Choice):
        # Optuna stores choices that are plain values only; None is one of them, tuples are not.
        return dimension.options[trial.suggest_categorical(key, list(range(len(dimension.options))))]
    if isinstance(dimension, et.Int):
        return trial.suggest_int(key, int(dimension.low), int(dimension.high), log=dimension.log)
    return trial.suggest_float(key, float(dimension.low), float(dimension.high), log=dimension.log)


class ExFuzzyLearner:
    """One equal-time learner fitted as FRRnew's harness fits its methods: ``fit(X, y)``, ``predict``."""

    def __init__(self, learner, params: dict, seed: int, n_classes: int):
        self.learner, self.params, self.seed, self.n_classes = learner, dict(params), int(seed), int(n_classes)

    def fit(self, X, y):
        model, fit_kwargs = self.learner.build(self.params, self.seed, self.n_classes, y, None, False)
        np.random.seed(self.seed % 2 ** 32)
        self.model = model.fit(np.asarray(X, dtype=np.float64), np.asarray(y).astype(int), **fit_kwargs) or model
        self.classes_ = np.arange(self.n_classes)
        return self

    def predict(self, X):
        return np.asarray(self.model.predict(np.asarray(X, dtype=np.float64))).reshape(-1)


def register(methods) -> None:
    """Add :data:`METHODS` to FRRnew's ``experiments.parity.methods`` (defaults, spaces, builders, rule counts)."""
    from benchmark_tabarena import EQUAL_TIME_REGISTRY
    learners = {name: EQUAL_TIME_REGISTRY[name] for name in METHODS}
    space, build, n_rules = methods.space, methods.build, methods.n_rules

    def space_with(name, trial):
        if name in learners:
            return {key: _suggest(trial, key, dim) for key, dim in sorted(learners[name].space.items())} \
                | {key: value for key, value in learners[name].default.items() if key not in learners[name].space}
        return space(name, trial)

    def build_with(name, params, seed, n_classes):
        if name in learners:
            return ExFuzzyLearner(learners[name], {**learners[name].default, **params}, seed, n_classes)
        return build(name, params, seed, n_classes)

    def n_rules_with(name, model):
        if name in learners:
            try:
                return float(learners[name].size(model.model)['n_rules'])
            except Exception:
                return float('nan')
        return n_rules(name, model)

    methods.space, methods.build, methods.n_rules = space_with, build_with, n_rules_with
    methods.DEFAULTS.update({name: dict(learner.default) for name, learner in learners.items()})
    methods.METHODS = list(methods.METHODS) + [name for name in METHODS if name not in methods.METHODS]


def main(argv=None):
    methods = external_learners._frrnew()
    register(methods)
    from experiments.parity import run
    run.OUT = os.environ['PARITY_OUT']
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'manifest':
        modes = ('default', 'tuned')
        return run.manifest(out=run.OUT, names=list(METHODS), modes=modes, name='exfuzzy.txt')
    return run.main(argv)


if __name__ == '__main__':
    sys.exit(main())

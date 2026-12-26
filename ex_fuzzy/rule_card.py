"""
Rule cards: one auditable record of a fitted rule model and the evidence for it.

A :class:`RuleCard` documents a fitted rule model the way Müller et al. (2026, "A New Perspective on XAI:
Scientific Theory Building for Auditable Artefacts") ask of an explanatory artefact: the *observation base* (the
data, by shape and SHA-256), the *hypothesis class* (the rule form: inference, terms, size), the *build algorithm*
(learner, parameters, seed, library version, and the surrogate record when the model imitates a black box), the
*model* itself (its rules as text and, optionally, its exact rule form), its *adequacy* (predictive quality,
coverage, per-rule evidence) and its *documentation* (claim scope and notes). It also follows the checks Méloux
et al. (2025, "The Dead Salmons of AI Interpretability", arXiv 2512.18792) ask of an interpretation:

- validity is stated: per-rule evidence (:func:`ex_fuzzy.rule_protocol.rule_evidence`) is *valid* on held-out
  data and *naive* on the training data, where the search that chose the rules is not accounted for;
- computational nulls: the same evidence with the evaluation labels permuted (every rule is then null, which
  checks the test) and for random rule bases of the same shape (:func:`ex_fuzzy.rule_protocol.random_rule_base`,
  the rule-model version of a randomly initialised network), each ``controls`` times;
- identifiability, optionally: the stability of the rules across models fitted on other splits
  (:func:`ex_fuzzy.rule_protocol.model_set_stability`);
- claim scope: a fixed statement that the evidence is descriptive association on the data named, not causation.

Every model that :func:`ex_fuzzy.rule_import.as_rule_classifier` reads can be carded: the library's learners, the
scikit-learn trees and ensembles, imported rule models and surrogates. A card is plain data (:meth:`RuleCard.to_dict`,
JSON-safe), and renders as JSON, Markdown and a self-contained HTML page; :meth:`RuleCard.from_json` reloads it.
"""
from __future__ import annotations

import datetime
import hashlib
import html
import json
import math
import platform
import time

import numpy as np

from . import rule_import
from . import rule_protocol

#: Format name and version written in every card.
CARD_FORMAT = 'ex_fuzzy.rule_card'
CARD_VERSION = 1

#: Default number of draws of each control (permuted labels, random rule bases).
CONTROL_DRAWS = 19

#: Longest ``repr`` of a parameter that is not a plain value.
_REPR_LENGTH = 200

#: Fixed statement of what the evidence of a card supports.
CLAIM_SCOPE = (
    'The evidence in this card is descriptive. For each rule it tests whether the samples the rule fires on hold '
    'more of its class than a random reordering of the labels would give, on the data named in this card. A '
    'significant rule is an association between a region of the inputs and a class on that data. It is not a '
    'causal claim, it does not extend to data from another distribution, and on the training data (naive '
    'evidence) it does not account for the search that chose the rules.')

#: Added to the claim scope of a surrogate.
SURROGATE_SCOPE = (
    'This model is a surrogate: its rules describe what the black box predicts, as far as its fidelity shows, '
    'not how the black box computes it.')

VALIDITY = {
    'valid': 'held-out data: the p-values are valid for each rule (Benjamini-Hochberg over the rules).',
    'naive': 'training data: naive p-values, which do not account for the search that chose the rules; a learner '
             'fitted to shuffled labels also gets small ones (rule_protocol.label_null_report calibrates them).',
}


# ----------------------------------------------------------------------------------------------------------
# Plain values
# ----------------------------------------------------------------------------------------------------------

def _jsonable(value):
    """``value`` with numpy scalars and arrays as Python values, tuples as lists and non-finite floats as None."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return repr(value)[:_REPR_LENGTH]


def _plain_params(estimator) -> dict:
    """The constructor parameters of an estimator: plain values as they are, others as a short ``repr``."""
    if not hasattr(estimator, 'get_params'):
        return None
    params = {}
    for key, value in estimator.get_params(deep=False).items():
        if isinstance(value, np.generic):
            value = value.item()
        params[key] = value if isinstance(value, (bool, int, float, str, type(None))) else repr(value)[:_REPR_LENGTH]
    return _jsonable(params)


def _qualified(obj) -> str:
    return type(obj).__module__ + '.' + type(obj).__qualname__


def _labels(y) -> np.ndarray:
    return np.asarray(getattr(y, 'values', y)).ravel()


def _data_entry(X, y) -> dict:
    """Size, SHA-256 and class counts of one data set. The hash is of ``X`` as float64 in C order (as
    ``surrogate_record_`` hashes its rows), or of its text when it is not numeric."""
    values = np.asarray(getattr(X, 'values', X))
    if values.ndim != 2:
        raise ValueError(f'X must be two-dimensional, got shape {values.shape}.')
    try:
        data = np.ascontiguousarray(values, dtype=float).tobytes()
        hashed = 'float64 C-order bytes'
    except (TypeError, ValueError):
        data = '\x1f'.join(map(str, values.ravel().tolist())).encode('utf-8')
        hashed = 'text of the values'
    entry = dict(n_samples=int(values.shape[0]), n_features=int(values.shape[1]),
                 sha256=hashlib.sha256(data).hexdigest(), hash_of=hashed)
    if y is not None:
        labels = _labels(y)
        if len(labels) != values.shape[0]:
            raise ValueError(f'X has {values.shape[0]} samples and y {len(labels)}.')
        found, counts = np.unique(labels, return_counts=True)
        entry['class_counts'] = [[_jsonable(label), int(count)] for label, count in zip(found, counts)]
    return entry


# ----------------------------------------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------------------------------------

def _model_section(source, model: rule_import.RuleBasedClassifier, include_rule_form: bool) -> dict:
    out = dict(source_class=_qualified(source), rule_form_class=_qualified(model),
               inference=rule_protocol._inference_kind(model), link=model.link if model.mixture is not None else None,
               terms=rule_protocol._terms_kind(model), classes=_jsonable(list(model.classes_)),
               feature_names=[str(variable.name) for variable in model.rule_base.antecedents],
               size=_jsonable(model.complexity()), rules_text=model.print_rules(return_rules=True) or '')
    out['rule_form'] = out['rule_form_error'] = None
    if include_rule_form:
        try:
            out['rule_form'] = rule_import.save_rule_classifier(model)
        except ValueError as error:
            out['rule_form_error'] = str(error)
    return out


def _build_section(source, model: rule_import.RuleBasedClassifier) -> dict:
    from . import __version__

    import sklearn

    learner = source
    if isinstance(source, rule_import.RuleBasedClassifier):
        learner = getattr(source, 'learner_', None)
    params = None if learner is None else _plain_params(learner)
    seed = (params or {}).get('random_state')
    out = dict(learner=None if learner is None else _qualified(learner), params=params,
               random_state=seed if isinstance(seed, int) else None,
               note=None if learner is not None else
               'The model was given as a rule form: how it was learned is not recorded.',
               ex_fuzzy_version=str(__version__), numpy_version=np.__version__, sklearn_version=sklearn.__version__,
               python_version=platform.python_version(), surrogate=None)
    record = getattr(model, 'surrogate_record_', getattr(source, 'surrogate_record_', None))
    if record is not None:
        out['surrogate'] = _jsonable(dict(record=record,
                                          fidelity=getattr(model, 'fidelity_', record.get('fidelity'))))
    return out


def _evidence_summary(evidence: dict, validity: str, data: str) -> dict:
    out = {key: value for key, value in evidence.items() if key != 'rules'}
    out.update(data=data, validity=validity, validity_note=VALIDITY[validity])
    return out


def _rule_rows(report: dict, evidence: dict, train_evidence, alpha: float) -> list:
    """One row per rule: its text and class, the report's values and the evidence on each set."""
    rows = []
    for index, row in enumerate(report['rules']):
        out = dict(index=row['index'], rule=row['rule'], **{'class': row['class']}, for_class=row['for_class'],
                   n_conditions=row['n_conditions'], coverage=row['coverage'], support=row['support'],
                   confidence=row['confidence'])
        for name in ('win_share', 'mean_abs_contribution'):
            if name in row:
                out[name] = row[name]
        found = evidence['rules'][index]
        out.update(n_covered=found['n_covered'], lift=found['lift'], z=found['z'], p_value=found['p_value'],
                   q_value=found['q_value'], p_method=found['p_method'],
                   significant=found['q_value'] is not None and found['q_value'] <= alpha)
        if train_evidence is not None:
            naive = train_evidence['rules'][index]
            out.update(train_q_value=naive['q_value'],
                       train_significant=naive['q_value'] is not None and naive['q_value'] <= alpha)
        rows.append(out)
    return rows


def _shape(report: dict, evidence: dict) -> dict:
    return dict(share_significant=evidence['share_significant'], any_significant=evidence['n_significant'] > 0,
                coverage_significant=evidence['coverage_significant'], coverage=report['coverage']['coverage'],
                overlap=report['coverage']['overlap'], accuracy=report['predictive']['accuracy'],
                skipped=evidence['monte_carlo_skipped'] is not None)


def _mean(draws: list, key: str):
    values = [float(draw[key]) for draw in draws if draw.get(key) is not None]
    return float(np.mean(values)) if values else None


def _at_least(observed, draws: list, key: str):
    """``(1 + #{draws >= observed}) / (n + 1)``: the share of the control that reaches the observed value."""
    values = [float(draw[key]) for draw in draws if draw.get(key) is not None]
    if observed is None or not values:
        return None
    return float((1 + sum(value >= float(observed) for value in values)) / (len(values) + 1))


RANDOM_TERMS = ('auto', 'model')


def _random_terms(model, random_terms, X_partitions) -> tuple:
    """``(variables or None, description, vocabulary)`` of the random rule bases (see ``RuleCard.from_model``)."""
    from . import utils

    if not isinstance(random_terms, str):
        variables = list(random_terms)
        return variables, 'given linguistic variables', rule_protocol.random_rule_vocabulary(model, variables)
    vocabulary = rule_protocol.random_rule_vocabulary(model)
    if random_terms == 'model' or vocabulary['n_conditions_new'] > 0:
        return None, "the model's own terms", vocabulary
    # Every term of the rule form is used by its rules (a vocabulary the learner made for them): draw from
    # partitions of the samples instead, of the same kind of term.
    names = [variable.name for variable in model.rule_base.antecedents]
    if rule_protocol._terms_kind(model) == 'crisp':
        variables, what = _quantile_intervals(X_partitions, names), 'crisp tertile intervals'
    else:
        variables = utils.construct_partitions(X_partitions, model.rule_base.fuzzy_type())
        what = 'fuzzy quantile partitions (utils.construct_partitions)'
    return (variables, f"{what} of the training samples, as every term of the model's rule form is used by its rules",
            rule_protocol.random_rule_vocabulary(model, variables))


def _quantile_intervals(X, names: list, n_terms: int = 3) -> list:
    """Crisp linguistic variables: for every column of ``X``, the intervals between its quantiles at
    ``1/n_terms, ..., (n_terms - 1)/n_terms`` (repeated cut points merged; a constant column gets one interval
    that holds everywhere, which random rules never use)."""
    from . import fuzzy_sets as fs

    values = np.asarray(getattr(X, 'values', X), dtype=float)
    variables = []
    for column, name in zip(values.T, names):
        finite = column[np.isfinite(column)]
        cuts = np.unique(np.quantile(finite, np.arange(1, n_terms) / n_terms)) if finite.size else np.zeros(0)
        bounds = [-np.inf, *cuts.tolist(), np.inf]
        variables.append(fs.fuzzyVariable(str(name), [fs.intervalFS(f'q{k}', low, high)
                                                      for k, (low, high) in enumerate(zip(bounds, bounds[1:]))]))
    return variables


def _controls_section(model, X, y, observed: dict, firing, draws: int, data: str, alpha: float, n_permutations: int,
                      rng: np.random.Generator, random_terms, X_partitions) -> dict:
    """The evidence of ``model`` with ``y`` permuted, and of random rule bases of its shape, ``draws`` times each."""
    labels = _labels(y)
    permuted = []
    for _ in range(draws):
        evidence = rule_protocol.rule_evidence(model, X, labels[rng.permutation(len(labels))], alpha=alpha,
                                               n_permutations=n_permutations, firing=firing,
                                               random_state=int(rng.integers(2 ** 31 - 1)))
        permuted.append(dict(share_significant=evidence['share_significant'],
                             any_significant=evidence['n_significant'] > 0,
                             skipped=evidence['monte_carlo_skipped'] is not None))
    random, redrawn, error, terms, vocabulary = [], 0, None, None, None
    try:
        variables, terms, vocabulary = _random_terms(model, random_terms, X_partitions)
    except ValueError as failure:
        if not isinstance(random_terms, str):
            raise  # given variables that do not fit the model
        error, draws_random = str(failure), 0
    else:
        draws_random = draws
    for _ in range(draws_random):
        try:
            randomised = rule_protocol.random_rule_base(model, random_state=rng, variables=variables)
        except ValueError as failure:
            error = str(failure)
            break
        redrawn += randomised.random_attempts_
        random_firing = randomised.firing(X)
        report = rule_protocol.rule_report(randomised, X, y, per_rule=False, firing=random_firing)
        evidence = rule_protocol.rule_evidence(randomised, X, y, alpha=alpha, n_permutations=n_permutations,
                                               firing=random_firing, random_state=int(rng.integers(2 ** 31 - 1)))
        random.append(_shape(report, evidence))

    keys = ('share_significant', 'any_significant', 'coverage_significant', 'coverage', 'overlap', 'accuracy')
    return dict(
        data=data, draws=int(draws),
        observed={key: observed[key] for key in keys},
        permuted_labels=dict(
            what='the model kept, the labels of the evaluation data permuted: every rule is null, so this checks the '
                 'per-rule test (Benjamini-Hochberg bounds the chance of any significant rule by alpha).',
            n=len(permuted), n_skipped=sum(draw['skipped'] for draw in permuted),
            share_significant=_mean(permuted, 'share_significant'),
            any_significant=_mean(permuted, 'any_significant')),
        random_rule_base=dict(
            what='random rule bases of the same shape (rule_protocol.random_rule_base): what a model of this size '
                 'and form scores without having learned anything.',
            terms=terms, vocabulary=vocabulary,
            n=len(random), n_skipped=sum(draw['skipped'] for draw in random), redrawn=int(redrawn), error=error,
            **{key: _mean(random, key) for key in keys},
            p_value={key: _at_least(observed[key], random, key)
                     for key in ('share_significant', 'coverage_significant', 'accuracy')}))


def _stability_section(model, other_models, reference_X, random_state) -> dict:
    if isinstance(other_models, dict):
        if 'n_fits' not in other_models or 'spatial' not in other_models:
            raise ValueError('other_models as a dict must be a rule_protocol.model_set_stability result.')
        return _jsonable(dict(other_models, source='given'))
    if reference_X is None:
        raise ValueError('Stability needs X_test or X_train as reference samples.')
    result = rule_protocol.model_set_stability([model, *other_models], reference_X, random_state=random_state)
    return _jsonable(dict(result, source='computed: this model first, then other_models, on the evaluation samples'))


# ----------------------------------------------------------------------------------------------------------
# The card
# ----------------------------------------------------------------------------------------------------------

class RuleCard:
    """
    An auditable record of one fitted rule model and its evidence (see the module docstring).

    Build it with :meth:`from_model`; it holds plain data (:meth:`to_dict`), and renders as JSON, Markdown and
    HTML. In Jupyter it shows as HTML.
    """

    def __init__(self, data: dict):
        if not isinstance(data, dict) or data.get('format') != CARD_FORMAT:
            raise ValueError(f'Not a rule card: the format must be {CARD_FORMAT!r}.')
        if data.get('version') != CARD_VERSION:
            raise ValueError(f"Unknown rule card version {data.get('version')!r}.")
        self._data = data

    @classmethod
    def from_model(cls, model, X_train=None, y_train=None, X_test=None, y_test=None, controls: int = CONTROL_DRAWS,
                   random_state=None, notes=None, other_models=None, alpha: float = 0.05,
                   n_permutations: int = rule_protocol.EVIDENCE_PERMUTATIONS, random_terms='auto',
                   include_rule_form: bool = True) -> 'RuleCard':
        """
        The card of a fitted rule model.

        Args:
            model: anything :func:`ex_fuzzy.rule_import.as_rule_classifier` accepts.
            X_train, y_train: the data the model was fitted on (optional). With labels, its evidence there is
                reported as *naive*.
            X_test, y_test: held-out data (optional). With labels, the adequacy, the evidence (*valid*) and the
                controls are computed on it; without, on the training data.
            controls: draws of each control (permuted labels, random rule bases); 0 or None for none.
            random_state: seed of the controls, of the Monte Carlo tests of fuzzy rules and of the stability subset.
            notes: a string or a list of strings, kept with the claim scope.
            other_models: models of the same learner fitted on other splits (stability of this model with them,
                by :func:`ex_fuzzy.rule_protocol.model_set_stability` on the evaluation samples), or a
                ``model_set_stability`` result. None (default) for no stability.
            alpha: level of the counts of significant rules.
            n_permutations: permutations of the Monte Carlo test of fuzzy rules (crisp rules are tested exactly).
            random_terms: terms of the random rule bases. ``'model'``: the model's own
                (:func:`ex_fuzzy.rule_protocol.random_rule_base`). ``'auto'`` (default): the model's own, unless
                every term of its rule form is used by its rules (a vocabulary the learner made for them, with the
                labels, as FERL's and exact imports' are; see :func:`ex_fuzzy.rule_protocol.random_rule_vocabulary`);
                then partitions of ``X_train`` (or of the evaluation samples), which use no labels: crisp tertile
                intervals for crisp rules, ``utils.construct_partitions`` for fuzzy ones. Or a list of linguistic
                variables, one per feature.
            include_rule_form: keep the rule form as :func:`ex_fuzzy.rule_import.save_rule_classifier` text, which
                :meth:`load_model` reads back; it can be long for a large ensemble.

        Raises:
            ValueError: for a test or training set whose ``X`` and ``y`` disagree, labels without samples, a bad
                ``controls`` or a stability request without samples.
            TypeError: for a model with no rule form.
        """
        start = time.perf_counter()
        if (y_train is not None and X_train is None) or (y_test is not None and X_test is None):
            raise ValueError('Labels were given without their samples.')
        draws = int(controls or 0)
        if draws < 0:
            raise ValueError(f'controls must be at least 0, got {controls}.')
        if isinstance(random_terms, str) and random_terms not in RANDOM_TERMS:
            raise ValueError(f'random_terms must be one of {RANDOM_TERMS} or a list of linguistic variables, '
                             f'got {random_terms!r}.')
        if notes is None:
            notes = []
        elif isinstance(notes, str):
            notes = [notes]
        rule_form = rule_import.as_rule_classifier(model)
        rng = np.random.default_rng(random_state)

        def seed() -> int:
            return int(rng.integers(2 ** 31 - 1))

        data = dict(train=None if X_train is None else _data_entry(X_train, y_train),
                    test=None if X_test is None else _data_entry(X_test, y_test))
        card = dict(format=CARD_FORMAT, version=CARD_VERSION,
                    created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                    model=_model_section(model, rule_form, include_rule_form), data=data,
                    build=_build_section(model, rule_form), adequacy=None, controls=None, stability=None)

        if y_test is not None:
            X_eval, y_eval, set_name, validity = X_test, y_test, 'test', 'valid'
        elif y_train is not None:
            X_eval, y_eval, set_name, validity = X_train, y_train, 'train', 'naive'
        else:
            X_eval = y_eval = set_name = validity = None

        if X_eval is not None:
            firing = rule_form.firing(X_eval)
            report = rule_protocol.rule_report(rule_form, X_eval, y_eval, per_rule=True, firing=firing)
            evidence = rule_protocol.rule_evidence(rule_form, X_eval, y_eval, alpha=alpha,
                                                   n_permutations=n_permutations, firing=firing, random_state=seed())
            train_report = train_evidence = None
            if set_name == 'test' and y_train is not None:
                train_report = rule_protocol.rule_report(rule_form, X_train, y_train, per_rule=False)
                train_evidence = rule_protocol.rule_evidence(rule_form, X_train, y_train, alpha=alpha,
                                                             n_permutations=n_permutations, random_state=seed())
            card['adequacy'] = _jsonable(dict(
                data=set_name,
                predictive={set_name: report['predictive'],
                            **({'train': train_report['predictive']} if train_report else {})},
                coverage={set_name: report['coverage'],
                          **({'train': train_report['coverage']} if train_report else {})},
                evidence={set_name: _evidence_summary(evidence, validity, set_name),
                          **({'train': _evidence_summary(train_evidence, 'naive', 'train')}
                             if train_evidence else {})},
                share_significant=evidence['share_significant'],
                rules=_rule_rows(report, evidence, train_evidence, alpha)))
            if draws:
                card['controls'] = _jsonable(_controls_section(
                    rule_form, X_eval, y_eval, _shape(report, evidence), firing, draws, set_name, alpha,
                    n_permutations, rng, random_terms, X_train if X_train is not None else X_eval))

        if other_models is not None:
            reference = X_test if X_test is not None else X_train
            card['stability'] = _stability_section(rule_form, other_models, reference, seed())

        scope = [CLAIM_SCOPE] + ([SURROGATE_SCOPE] if card['build']['surrogate'] else [])
        card['claim_scope'] = dict(statement=' '.join(scope), notes=[str(note) for note in notes])
        card['settings'] = _jsonable(dict(alpha=alpha, n_permutations=int(n_permutations), controls=draws,
                                          random_terms=random_terms if isinstance(random_terms, str) else 'given',
                                          random_state=random_state if isinstance(random_state, (int, np.integer))
                                          else None,
                                          seconds=time.perf_counter() - start))
        return cls(card)

    # ------------------------------------------------------------------------------------------------------
    # Plain data
    # ------------------------------------------------------------------------------------------------------

    def to_dict(self) -> dict:
        """The card as plain data (a copy), which ``json.dumps`` accepts."""
        return json.loads(json.dumps(self._data))

    def to_json(self, indent: int = 2) -> str:
        """The card as JSON text, which :meth:`from_json` reads back."""
        return json.dumps(self._data, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> 'RuleCard':
        """The card written by :meth:`to_json`.

        Raises:
            ValueError: if the text is not a rule card.
        """
        return cls(json.loads(text))

    def load_model(self) -> rule_import.RuleBasedClassifier:
        """The model's rule form, loaded from the card.

        Raises:
            ValueError: if the card was made without it.
        """
        text = self._data['model'].get('rule_form')
        if not text:
            raise ValueError('This card holds no rule form (include_rule_form was False or it could not be saved).')
        return rule_import.load_rule_classifier(text)

    def __getitem__(self, key):
        return self._data[key]

    def __eq__(self, other):
        return isinstance(other, RuleCard) and other._data == self._data

    def __repr__(self):
        size = self._data['model']['size']
        return (f"RuleCard({self._data['model']['source_class'].rsplit('.', 1)[-1]}, {size['n_rules']} rules, "
                f"evaluated on {(self._data['adequacy'] or {}).get('data')})")

    # ------------------------------------------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------------------------------------------

    def _blocks(self, max_rules: int, max_text_lines: int) -> tuple:
        """``(title, sections)``; each section is ``(heading, blocks)``, each block ``(kind, content)`` with kind
        ``'p'`` (text), ``'list'`` (items), ``'pre'`` (text) or ``'table'`` (``(header, rows)``)."""
        d = self._data
        m, b = d['model'], d['build']
        title = f"Rule card: {m['source_class'].rsplit('.', 1)[-1]}"
        sections = []

        sections.append(('Claim scope', [('p', d['claim_scope']['statement'])]
                         + ([('list', d['claim_scope']['notes'])] if d['claim_scope']['notes'] else [])))

        size = m['size']
        lines = m['rules_text'].splitlines()
        shown = '\n'.join(lines[:max_text_lines])
        if len(lines) > max_text_lines:
            shown += f'\n... {len(lines) - max_text_lines} more lines in to_dict()["model"]["rules_text"]'
        sections.append(('Model', [
            ('list', [f"Rule form: {m['inference']}" + (f" (link {m['link']})" if m['link'] else '')
                      + f", {m['terms']} terms", f"Classes: {', '.join(map(str, m['classes']))}",
                      f"Size: {size['n_rules']} rules, {size['n_conditions']} conditions, mean length "
                      f"{_fmt(size['mean_rule_length'])}, {size['n_features_used']} of {len(m['feature_names'])} "
                      'features used']),
            ('pre', shown)]))

        rows = []
        for name in ('train', 'test'):
            entry = d['data'][name]
            if entry:
                counts = entry.get('class_counts')
                rows.append([name, entry['n_samples'], entry['n_features'], entry['sha256'][:16] + '...',
                             ', '.join(f'{label}: {count}' for label, count in counts) if counts else '-'])
        sections.append(('Data (observation base)', [('table', (['set', 'samples', 'features', 'SHA-256', 'classes'],
                                                                rows))] if rows else [('p', 'No data given.')]))

        items = [f"Learner: {b['learner'] or '-'}", f"Seed: {b['random_state']}",
                 f"ex-fuzzy {b['ex_fuzzy_version']}, numpy {b['numpy_version']}, scikit-learn "
                 f"{b['sklearn_version']}, Python {b['python_version']}"]
        if b['note']:
            items.append(b['note'])
        if b['params']:
            items.append('Parameters: ' + ', '.join(f'{key}={value}' for key, value in b['params'].items()))
        blocks = [('list', items)]
        if b['surrogate']:
            record, fidelity = b['surrogate']['record'], b['surrogate']['fidelity'] or {}
            blocks.append(('p', f"Surrogate of {record.get('black_box')}, augmentation {record.get('augment')}, "
                                f"labels {record.get('labels')}, {record.get('n_fit')} fitted rows, "
                                f"{record.get('n_holdout')} held out, {record.get('n_synthetic')} synthetic."))
            blocks.append(('table', (['fidelity on', 'agreement', 'mean total variation'],
                                     [[part, _fmt(values.get('agreement')), _fmt(values.get('mean_total_variation'))]
                                      for part, values in fidelity.items()])))
        sections.append(('Build', blocks))

        a = d['adequacy']
        if a:
            sets = list(a['predictive'])
            metrics = [('accuracy', 'predictive'), ('balanced_accuracy', 'predictive'), ('log_loss', 'predictive'),
                       ('roc_auc', 'predictive'), ('coverage', 'coverage'), ('overlap', 'coverage')]
            rows = [[metric] + [_fmt(a[group][name].get(metric)) for name in sets] for metric, group in metrics]
            rows.append(['share of significant rules']
                        + [_fmt(a['evidence'][name]['share_significant']) for name in sets])
            blocks = [('table', (['metric'] + sets, rows))]
            for name in sets:
                e = a['evidence'][name]
                text = (f"Evidence on {name} ({e['validity']}): {e['n_significant']} of {e['n_rules']} rules "
                        f"significant at q <= {_fmt(e['alpha'])}, covering {_fmt(e['coverage_significant'])} of "
                        f"the samples. {e['validity_note']}")
                if e.get('monte_carlo_skipped'):
                    text += f" {e['monte_carlo_skipped']}"
                blocks.append(('p', text))
            sections.append((f"Adequacy (on {a['data']})", blocks))

            train = any('train_q_value' in row for row in a['rules'])
            header = ['#', 'rule', 'class', 'coverage', 'confidence', 'lift', f"q ({a['data']})"]
            header += ['q (train, naive)'] if train else []
            header += ['significant']
            rows = []
            for row in a['rules'][:max_rules]:
                rows.append([row['index'], row['rule'], row['class'] if row['for_class'] else f"not {row['class']}",
                             _fmt(row['coverage']), _fmt(row['confidence']), _fmt(row['lift']), _fmt(row['q_value'])]
                            + ([_fmt(row.get('train_q_value'))] if train else [])
                            + ['yes' if row['significant'] else 'no'])
            blocks = [('table', (header, rows))]
            if len(a['rules']) > max_rules:
                blocks.append(('p', f"{len(a['rules']) - max_rules} more rules in to_dict()['adequacy']['rules']."))
            sections.append(('Evidence per rule', blocks))

        c = d['controls']
        if c:
            labels, random = c['permuted_labels'], c['random_rule_base']
            keys = [('share of significant rules', 'share_significant'),
                    ('any significant rule', 'any_significant'),
                    ('coverage of significant rules', 'coverage_significant'),
                    ('coverage', 'coverage'), ('overlap', 'overlap'), ('accuracy', 'accuracy')]
            rows = [[label, _fmt(c['observed'][key]), _fmt(labels.get(key)), _fmt(random.get(key)),
                     _fmt(random['p_value'].get(key))] for label, key in keys]
            blocks = [('p', f"On {c['data']}, {c['draws']} draws of each control; the controls give means over the "
                            'draws (any significant rule: the share of draws with one). p: (1 + draws of the random '
                            'rule base at least as high) / (draws + 1).'),
                      ('table', (['', 'observed', 'permuted labels', 'random rule base', 'p (random)'], rows))]
            if random.get('terms'):
                vocabulary = random['vocabulary']
                blocks.append(('p', f"Random rule bases draw from {random['terms']}: "
                                    f"{vocabulary['n_conditions_available']} conditions, "
                                    f"{vocabulary['n_conditions_new']} of them not in the model."))
            if random.get('error'):
                blocks.append(('p', f"Random rule bases: {random['error']}"))
            sections.append(('Controls', blocks))

        s = d['stability']
        if s:
            rows = [[name, _fmt(s[name]['mean']), _fmt(s[name]['min']), _fmt(s[name]['max'])]
                    for name in ('prediction', 'spatial', 'spatial_weighted') if s.get(name)]
            blocks = [('p', f"{s['n_fits']} fits ({s.get('source')}), {s['n_reference']} reference samples."),
                      ('table', (['agreement of pairs of fits', 'mean', 'min', 'max'], rows))]
            if s.get('symbolic_reason'):
                blocks.append(('p', f"Symbolic stability: {s['symbolic_reason']}"))
            sections.append(('Stability', blocks))
        sections.append(('Record', [('p', f"Created {d['created_utc']} in {_fmt(d['settings']['seconds'])} s; "
                                          f"alpha {d['settings']['alpha']}, {d['settings']['n_permutations']} "
                                          f"permutations for fuzzy rules, seed {d['settings']['random_state']}.")]))
        return title, sections

    def to_markdown(self, max_rules: int = 30, max_text_lines: int = 60) -> str:
        """The card as Markdown; at most ``max_rules`` rows of the rule table and ``max_text_lines`` of rule text."""
        title, sections = self._blocks(max_rules, max_text_lines)
        out = [f'# {title}', '']
        for heading, blocks in sections:
            out += [f'## {heading}', '']
            for kind, content in blocks:
                if kind == 'p':
                    out += [content, '']
                elif kind == 'list':
                    out += [f'- {item}' for item in content] + ['']
                elif kind == 'pre':
                    out += ['```', content, '```', '']
                else:
                    header, rows = content
                    out += ['| ' + ' | '.join(map(_md_cell, header)) + ' |',
                            '|' + '|'.join(' --- ' for _ in header) + '|']
                    out += ['| ' + ' | '.join(map(_md_cell, row)) + ' |' for row in rows] + ['']
        return '\n'.join(out)

    def to_html(self, max_rules: int = 30, max_text_lines: int = 60, full_document: bool = True) -> str:
        """The card as HTML with its own style and no external resources: a whole page, or (``full_document``
        False) one ``<div>``."""
        title, sections = self._blocks(max_rules, max_text_lines)
        body = [f'<div class="exf-card"><h1>{html.escape(title)}</h1>']
        for heading, blocks in sections:
            body.append(f'<h2>{html.escape(heading)}</h2>')
            for kind, content in blocks:
                if kind == 'p':
                    body.append(f'<p>{html.escape(content)}</p>')
                elif kind == 'list':
                    body.append('<ul>' + ''.join(f'<li>{html.escape(str(item))}</li>' for item in content) + '</ul>')
                elif kind == 'pre':
                    body.append(f'<pre>{html.escape(content)}</pre>')
                else:
                    header, rows = content
                    body.append('<table><thead><tr>' + ''.join(f'<th>{html.escape(str(cell))}</th>' for cell in header)
                                + '</tr></thead><tbody>'
                                + ''.join('<tr>' + ''.join(f'<td>{html.escape(str(cell))}</td>' for cell in row)
                                          + '</tr>' for row in rows) + '</tbody></table>')
        body.append('</div>')
        fragment = _STYLE + '\n'.join(body)
        if not full_document:
            return fragment
        return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
                f'</head><body>{fragment}</body></html>')

    def _repr_html_(self) -> str:
        return self.to_html(full_document=False)


_STYLE = """<style>
.exf-card{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:14px;line-height:1.45;color:#1f2328;
max-width:72em}
.exf-card h1{font-size:1.4em;margin:.4em 0}.exf-card h2{font-size:1.1em;margin:1.2em 0 .4em;
border-bottom:1px solid #d0d7de}
.exf-card table{border-collapse:collapse;margin:.4em 0}.exf-card th,.exf-card td{border:1px solid #d0d7de;
padding:2px 8px;text-align:left;vertical-align:top}.exf-card th{background:#f6f8fa}
.exf-card pre{background:#f6f8fa;padding:8px;overflow-x:auto;white-space:pre;font-size:12px}
</style>
"""


def _fmt(value) -> str:
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        if value != 0 and abs(value) < 1e-3:
            return f'{value:.1e}'
        return f'{value:.3f}'
    return str(value)


def _md_cell(value) -> str:
    return str(value).replace('|', '\\|').replace('\n', ' ')

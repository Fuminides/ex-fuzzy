# Development context

## Repository and conventions

Ex-Fuzzy is an AGPL v3 Python library for interpretable fuzzy rule learning.
The Python package is `ex_fuzzy/`; tests are in `tests/`, opt-in
benchmarks in `benchmarks/`, examples in `Demos/`, and Sphinx sources in
`docs/source/`. Check packaging metadata for current versions and dependencies.

Use PascalCase classes, snake_case functions, UPPER_CASE constants, leading
underscores for private helpers, type hints, and Google-style docstrings.
Modules import each other with relative imports only. Tests, benchmarks and
demos import through the `ex_fuzzy` package, never the module files directly,
so every class and enum exists once per process. `ex_fuzzy/__init__.py` imports
lazily: register new submodules in `_SUBMODULES` and new top-level names in
`_EXPORTS`.
Load optional dependencies lazily and provide actionable installation errors.
Reject invalid input with `ValueError`, report recoverable problems with
`warnings.warn`, and keep `print` for verbose progress and reports.
Classifiers follow the scikit-learn `fit`/`predict` API: constructor arguments
are stored verbatim under their own names (derived state may be kept beside
them), `fit` returns the estimator, and `BaseFuzzyRulesClassifier` encodes
labels as consequent indexes for the search (`classes_`) and decodes them in
`predict`. Rule bases and `evalRuleBase` work on consequent indexes.
Never use interactive Git commands.

## Code map

All module paths below are relative to `ex_fuzzy/`.

| Area | Modules |
| --- | --- |
| Fuzzy sets and linguistic variables | `fuzzy_sets.py`, `utils.py`, `centroid.py` |
| Rule representation, inference, firing kernels | `rules.py` (dense `RuleSimple`, a code per feature; `SparseRule`, only the `(feature, code)` pairs, chosen by `rule_format` with `'auto'` switching above `DENSE_RULES_MAX_BYTES`; `rule_condition_arrays` gives any rules as CSR) |
| Genetic classification | `evolutionary_fit.py`, `evolutionary_backends.py`, `evolutionary_search.py`, `_problem.py` (optimizer-independent problem base and pymoo wrapper), `_growing_data.py` (training subset that grows during a pymoo search, `initial_data_fraction`); anytime searches: `time_limit` (constructor or fit, seconds from the start of `fit`) stops after the generation that crosses it (`stopped_by_time_`), and the backends' `deadline` / `on_generation` hooks give `search_log_` and, with `fit(record_incumbents=True)`, `incumbents_`: every solution the search would have returned, finalized after the search into its own classifier and timed; each equals a shorter run with the same seed (`tests/test_anytime_search.py`). Mine+Search's selection (`_fuzzy_association.select_rules`) takes a `deadline` too (`FuzzyRulesClassifier(time_limit=...)`) |
| Exact built-in objective | `_fitness.py`, `_array_fitness.py`, `_population_fitness.py` (CPU population batching), `_torch_fitness.py` (exact PyTorch population objective for EvoX devices), `_streamed_fitness.py` (the array objective with the samples streamed in batches, `batch_size`) |
| Population route selection | `_dispatch_profile.py` |
| Regression | `evolutionary_fit_regression.py` |
| High-level classifiers and mining | `classifiers.py`, `rule_mining.py` |
| Class probabilities of rule classifiers | `_proba.py` (`softmax(share_weight * share + strength_weight * beliefs)` with two weights fitted on the training data after the search; on `MasterRuleBase.proba_weights` for the genetic learner and imports, `proba_weights_` for Mine+Search; `calibrate_proba` refits them; None keeps the old division by the sum) |
| Evaluation and visualization | `eval_tools.py`, `eval_rules.py`, `vis_rules.py` |
| Statistical analysis | `bootstrapping_test.py`, `permutation_test.py` (a fitted model or rule kept fixed, labels or columns permuted: valid only on data it was not fitted on; column tests permute each feature independently within each class, Ojala and Garriga's test 2; ties count as extreme), `pattern_stability.py` |
| Persistence | `persistence.py` |
| Conformal prediction | `conformal.py` |
| Rule models from other learners | `rule_import.py` (`RuleBasedClassifier`; exact imports with crisp `fuzzy_sets.intervalFS` terms and `ds_mode=1`, snapped imports onto given partitions, probability surrogates, forests, bagging (feature subsets mapped back), gradient boosting and SAMME AdaBoost (`adaboost_rules`) as additive models through a `RuleMixture` with given weights; links `softmax`, `identity` and `normalize` (non-negative beliefs through `_proba.belief_probabilities` with the rule base's `proba_weights`, class priors where none fire); `OneVsRestRuleClassifier` / `one_vs_rest_classifier` combine one binary rule model per class exactly as scikit-learn's and the TabArena harness's one-vs-rest do (members keep their own inference; the shared rule base, member k's rules under consequent k, is what the protocol reads; saved as format version 3); `as_rule_classifier` also takes scikit-learn's `OneVsRestClassifier` and any object with `to_rule_classifier()`, which `FuzzyRulesClassifier` (Mine+Search) implements over the input columns, not its selected features; snapped ensembles refit those weights by distilling the ensemble's `predict_proba`, which `RuleMixture.fit` accepts as soft targets) |
| Evidential inference | `rule_import.RuleMasses` / `evidential_rule_classifier` (`RuleBasedClassifier(masses=...)`: Fuzzy-UCS's Dempster-Shafer combination, rule masses `w * mu` and frame, numerosities, the given order and the vacuous fallback at `EVIDENCE_EPS`, with its arithmetic; saved as document version 4, other models stay version 2); `fuzzy_sets.unionFS`, the maximum of Type-1 sets (`name;;union;...` in `persistence`), for conditions that list separate ranges; existing sets and inference paths are untouched |
| Rule models of other libraries | `rule_adapters.py` (`import_imodels`, `import_wittgenstein`, reached through `rule_import.as_rule_classifier` by the model's top-level module; every comparison becomes a `(low, high]` interval, strict bounds moved one float down with `nextafter`; RuleFit with linear terms needs `drop_linear=True`; RIPPER/IREP use `link='normalize'`; parity, threshold-edge inputs included, in `tests/test_rule_adapters.py`) |
| Rule surrogates of any classifier | `surrogate.py` (`fit_rule_surrogate`: any rule learner that `as_rule_classifier` reads, fitted to a black box's labels, `predict` or drawn from `predict_proba`, on the real rows plus optional synthetic ones near them (`munge`, Bucila et al. 2006, or `gaussian_noise`); a `holdout` share of the real rows is never fitted; `fidelity_` on the fitted, held-out and fresh synthetic rows; `surrogate_record_` keeps in plain values what is needed to audit or redo it (black box, learner and parameters, data hash, augmentation, seed, sizes, fidelity, rule base size). In a first check (2 datasets, FERL and Mine+Search, HistGradientBoosting) augmentation changed held-out fidelity by -1.5 to +1 point: not shown to help yet. `rule_import.fit_surrogate` is the older tree-on-`predict_proba` surrogate) |
| Evaluation protocol for any rule model | `rule_protocol.py` (through `rule_import.as_rule_classifier`, plain-data results: `rule_report` for size, predictive quality, coverage, overlap and per-rule values; `stability_report` / `model_set_stability` for refits at the prediction, spatial and symbolic levels; `spatial_similarity` matches rules by fuzzy Jaccard of their firing vectors on reference data, so it also compares exact imports; `rule_evidence` tests each rule's class enrichment by permutation (exact hypergeometric for crisp rules, Monte Carlo for fuzzy ones, sums streamed in blocks of samples; valid on held-out data, naive on training data); `label_null_report` / `null_calibration` refit the learner on shuffled labels and calibrate each rule's `z` by the max-T method, `calibrated_p_values` from stored numbers. A simulation on pure noise (size-capped trees, 1,000 datasets, 19 draws) gave a family-wise rate of 0.055 for the calibrated test against 1.0 for the naive one) |
| Rule cards | `rule_card.py` (`RuleCard.from_model`: one auditable record of any model `as_rule_classifier` reads, after Müller et al. 2026's auditable artefacts and Méloux et al. 2025's nulls: rules as text and the saved rule form, data shape and SHA-256, learner, parameters, seed and versions, the surrogate record, `rule_report` and per-rule `rule_evidence` on the test set (valid) and the training set (naive), controls with permuted test labels and random rule bases (`rule_protocol.random_rule_base`: the model's variables, rules per class, rule lengths, weights and inference kept, the features and terms of every rule drawn; `controls` draws, 19 by default), optional `model_set_stability` with `other_models`, a fixed claim scope and notes; `to_dict`/`to_json`/`from_json`, `to_markdown`, self-contained `to_html`, `_repr_html_`, `load_model`) |
| Other learners | `ferl.py` (compact and medium FERL), `ferl_deep.py` (`DeepFERL`); both have an exact rule form (`to_rule_classifier`, `rule_import.import_ferl` / `import_deep_ferl`: every node FERL's soft mode votes with, or every DeepFERL leaf, is a rule weighted by its class distribution, `link='normalize'`; learned splits are `fuzzy_sets.rampFS`, DeepFERL's bounded-support gates `supportFS`, and a path's tests of one feature one `productFS`, built by `rule_import.additive_fuzzy_rule_classifier`; the three sets have no domain, are written exactly by `persistence`, and the forms agree with the models to ~1e-16 in `tests/test_ferl_rule_form.py`; only FERL's `soft` mode is additive), `_evidence.py` (shared Dempster--Shafer combination), `ferl_partitions.py`, `tree_learning_new/`, `cognitive_maps.py` |

PyMoo is the default backend and supports checkpoints. The fitting problems
subclass `_problem.Problem`, not pymoo's; pymoo is imported only when the PyMoo
backend runs, which wraps problems with `as_pymoo_problem`. Keep module-level
pymoo imports out of the package
(`tests/test_optional_pymoo.py` checks it). EvoX classification scores
whole generations through `FitRuleBase._evaluate_gene_population`, sharing the
fit-local caches and batching, and on CUDA an exact PyTorch objective that each
fit verifies against the CPU before use. Consult
[the EvoX documentation](../docs/source/evox_backend.rst) and implementation for
current device support; old JAX descriptions and blanket GPU speed claims are stale.
Fuzzy sets include Type-1, interval Type-2, and general Type-2; fast paths support
only subsets of those cases. Conformal prediction requires a held-out calibration
set separate from training and final evaluation data.

## Performance invariants

Before changing `FitRuleBase`, `_fitness.py`, `_array_fitness.py`, or firing
kernels in `rules.py`, read [SPEED_UP.md](performance/SPEED_UP.md) and
[SPEED_UP_REVIEW.md](performance/SPEED_UP_REVIEW.md).

- Preserve objective values bit for bit, including reduction and pruning order.
  Numerical closeness is insufficient: small changes can alter the entire search.
- The object constructor and `_fitness.score_rulebase` remain the oracle and
  fallback, and build final models, checkpoints, and objects for custom losses.
  `FitRuleBase._array_score` returns `None` for unsupported cases.
- NumPy reduction layout and pairwise summation affect exactness. Compare new
  reductions with the reference across relevant types and array layouts.
- The objective is the macro F1 of the pruned rule base minus the class-coverage
  and compactness penalties. Every evaluator computes exact integer counts and
  finishes with `_fitness._macro_f1` and `_fitness._penalized_objective`; keep
  the float arithmetic in those two functions so the evaluators agree. A sample
  whose association degrees are all 0 is won by no rule (also for pruning
  accuracy) and predicted as the training majority class
  (`_fitness._majority_class`, `_LabelDomain.majority`), or -1 with
  `allow_unknown`; `MasterRuleBase` inference does the same via `class_priors`. With
  `pareto=True` (`algorithm='nsga2'`) the scalar routes return
  `(accuracy, compactness)`, and `accuracy - alpha * compactness` must equal the
  scalar objective bit for bit. The batched population and PyTorch routes are
  scalar-only, so Pareto problems use the scalar routes and the fitness cache.
- The PyTorch objective reproduces NumPy's pairwise sums and left-to-right
  products, and returns integer counts for NumPy to finish. Its runtime
  verification is a safety net, not a substitute for parity tests.
- With `batch_size`, `_streamed_fitness.score_candidate` must equal
  `_array_fitness.score_candidate` bit for bit. Counts add up across batches;
  sums go through `_StreamingSum`, which reproduces NumPy's order for the
  sum's layout. That order changed between releases (NumPy <= 2.2 buffers
  rows longer than `np.getbufsize()`, 2.3 does not, and both buffer the strided
  Type-2 denominator), so `Summation.measure` checks it when a fit starts. A
  reduction added to `_fitness._dominance` needs its streamed counterpart.
- `initial_data_fraction` is the one search option that is not exact: it
  scores early generations on growing subsets and so changes seeded fits.
  Unset, nothing changes. `FitRuleBase._activate_rows` must switch every
  row-dependent state; a new cache or table derived from `X`, `y` or the
  memberships belongs in `_forget_row_state`.
- Fit-local fitness/firing caches and packed memberships must remain bounded and
  scoped to a fit, with cleanup on success and failure. Do not make them global.
- Respect fast-path eligibility and preserve logical evaluation counts even on
  cache hits. Keep custom-loss, checkpoint, and worker fallbacks intact.
- A rule is identified by its antecedents, consequent and modifiers, never by
  its score, weight or accuracy. `RuleSimple` equality and hashing, rule-base
  duplicate removal and the array decoder's per-class dedup must agree, and the
  first occurrence keeps its weight. A `SparseRule` equals, and hashes as, the
  dense rule with the same conditions (`_SparseAntecedents` compares equal to the
  dense tuple), so identities, stored `rule_keys_` and dedup ignore the format.
- Firing visits only the conditions of each rule (and fuzzifies only the features
  some rule uses). This is exact, not close: a don't-care contributes 1, and
  NumPy's product and minimum reduce the feature axis left to right, so leaving
  the ones out changes no bit; sparse rule bases reduce all rules with
  `np.multiply.reduceat` in the same order. A reduction that reorders the
  conditions (pairwise, SIMD lanes) would break this and the evaluators' parity.
  `MasterRuleBase` fires samples in blocks above `FIRING_BLOCK_BYTES`; every
  sample is computed alone, so blocks never change results.
- The genetic learner takes `rule_format` too (`FitRuleBase.rule_format`, 'auto'
  by the importers' limit). Sparse candidates decode into `SparseRule` objects, and
  the array route decodes them into `rules._ConditionRows` (each rule's conditions,
  by feature, padded with -1): no structure grows with rules x features, and the
  CPU batched route, which holds dense rule arrays, is off. The array route
  also gathers conditions for dense rules on wide data (`condition_gather_ratio`),
  with the memberships of the used features only. The PyTorch device objective
  (`_torch_fitness`) holds each rule's conditions for both formats (`_condition_slots`,
  repeats found by a sort in `_repeated_rules`) and multiplies them slot by slot in
  feature order, so it serves sparse fits too. Every route must keep scoring a
  chromosome bit for bit as the dense gather does (`tests/test_sparse_genetic.py`,
  `tests/test_sparse_regression_torch.py`).
- The genetic regressor (`evolutionary_fit_regression`) has the same `rule_format`. Its
  NumPy objective decodes conditions (`_rule_conditions`; an invalid slot writes nothing
  there, unlike the classifier's -1) for the whole population at once and gathers them
  slot by slot from one membership table, always (the dense gather of every input and
  its knob `condition_gather_elements` are gone: it was slower at every size once the
  population is decoded together); `unique_antecedents` finds repeats with a sort of one
  integer per rule. Inside one `fit` the objective remembers the value of the chromosomes
  it has scored (`_memo_scope`, keyed by the rounded genes). That is right only while
  nothing but the genes changes during one `optimize`: the regressor passes no data
  schedule today, and anything that changes the problem during a run must clear that
  memory or run outside the scope. Its float32 PyTorch objective keeps the dense gather and
  `.prod` for dense rules, so seeded EvoX fits stay as they were on every device, and
  holds conditions only for sparse rules (equal up to float32 rounding).
- A condition of a rule is an integer code of its variable (`fuzzyVariable.condition`): the term index
  or, with `ordinal_conditions`, a code past the terms for `at least` / `at most`. The extra conditions
  are extra rows of `fuzzyVariable.compute_memberships` (and columns of the packed table), and the term
  gene is remapped onto `FitRuleBase.n_term_codes`, which equals the term counts when the option is off,
  so every evaluator and decoder handles them without a branch. Code that sizes or indexes by terms
  (`len(variable)`) must use `fuzzy_sets.condition_count` / `condition_label` instead. Off, the encoding
  and every seeded fit must equal the recorded ones (`tests/test_ordinal_conditions.py`).
- Do not present kernel timings as complete-fit gains or benchmark prototypes
  as shipped capabilities.

## Validation

Install from source with `pip install -e .`; use `pip install -e ".[evox]"`
when the optional backend is needed. Run relevant tests with `pytest tests/` or
selected test files. Fixtures live in `tests/conftest.py`.

For evaluator changes, relevant suites include `test_array_evaluation.py`,
`test_genetic_fitness_semantics.py`, `test_fast_fitness.py`, cache tests,
`test_population_evaluation.py`, `test_route_dispatch.py`,
`test_evox_population.py` and `test_streamed_fitness.py`.
Measure complete seeded fits with
`python benchmarks/benchmark_evaluator_variants.py`, and EvoX fits with
`python benchmarks/benchmark_evox_routes.py`; both refuse timings unless
variants produce identical results. Avoid competing workloads during timing.
See the speedup records for workload-specific reproduction commands and limitations.

The README accuracy figure comes from `benchmarks/benchmark_keel.py`, one
result per (dataset, method) pair, spread over CERES by
`benchmarks/cluster/submit_keel.sh` and published by
`benchmarks/aggregate_keel.py`, which refuses to publish an incomplete grid.
Read [the KEEL protocol](../docs/performance/keel_protocol.md) before changing the
protocol or quoting its numbers. It measures defaults plus a stated GA search
budget, not tuned models.

`benchmarks/benchmark_tabarena.py` runs the same learners and the interpretable
baselines on two benchmarks of the TabArena code base, with
`benchmarks/aggregate_tabarena.py` to publish them. `--benchmark tabarena-v0.1`
(`tabarena_tasks.py`) reads data and splits from OpenML (its split endpoint failed
from 2026-12-02 and worked again on 2026-12-10; OpenML's cache, `~/.openml` by default,
keeps the split files once read). `--benchmark beyondarena` (`beyondarena_tasks.py`, table
written by `make_beyondarena_tasks.py`) reads the 98 classification datasets and
their official IID, temporal or grouped splits from the Hugging Face dataset
`TabArena/BeyondArena`, pinned to a revision and checked against the file hashes;
`--protocol core2k` is its leaderboard's split set. Results go to
`benchmarks/results/<benchmark>/`, one JSON per (task, method, split). Every unit with a
rule form also records the report on the test fold, `rule_evidence` on both folds (on at
most `EVIDENCE_MAX_SAMPLES` rows chosen from the fold and seed only) and stores its rule
form under `<task>/rules/`. `--null-draws B` adds B refits on shuffled training labels per
unit under `<task>/null/` (IID tasks only, `NULL_REGIMES`), with the learner's seed
unchanged; the aggregation of scores never reads them. A draw whose evidence is missing
(model over the report limit: `interpretability.reason`) is not a draw without rules
(`max_z` None): keep them apart when calibrating. imodels' `HSTreeClassifier` seeds its
inner tree only when `max_leaf_nodes` is given, so the harness passes the default 20;
`FIGSClassifier` ignores `random_state` on multiclass data, so `run_unit` seeds NumPy's
global generator before every fit. One-vs-rest rules of additive members that push towards
"the rest" speak against their class (`for_class` False) and are measured on the other labels.
`--equal-time T` runs the equal-time protocol (`benchmarks/equal_time.py`, decided with the user on
2026-12-11) on its own registry (`EQUAL_TIME_REGISTRY`: one learner per family with size searched, no black
boxes, `exfuzzy-ga-pop100` for the pilot only) into `benchmarks/results/<benchmark>-equal-time/`: T charged
seconds (fits and validation scoring only) per learner and split, an 80/20 inner split and no refit (the split
follows the regime as TabArena's `resolve_holdout_split` at cba23a7 does: stratified for IID, the latest fifth
in time for temporal tasks, group-disjoint for grouped ones, per `group_labels`; `time_intervals` and
`_grouped_holdout` were checked to give TabArena's folds exactly; the BeyondArena table carries `time_on`,
`group_labels` and `stratify_on`, and `TaskData.groups` keeps the group column), a random
search with the default first and configuration k fixed by (learner, k), stopping once past T with at least 26
configurations, at 200, or at the hard cap; single fits cut at T (`Cutoff`, SIGALRM, so `--unit-timeout` is
refused with it). The genetic learner fills T with one search (`record_incumbents`; an incumbent is charged its
generation's end plus every finalization and validation up to it) and tunes 26 configurations apart. Results
keep the whole trajectory, every configuration scored on test off the clock (any of them can be the TabArena
column of a shorter budget, whose cuts differ), and `best_within` / `best_of_first` / `best_under_size` read any
budget, the TabArena column or a size cap back from it; the aggregation of the stated protocol refuses these
results. `benchmarks/aggregate_equal_time.py` publishes them
(`docs/performance/tabarena_equal_time.*`), with the output of `benchmarks/equal_time_stability.py`, which compares
the stored rule forms of different splits: it encodes the same raw rows with each split's own preprocessing, because
columns and category codes differ between splits and `model_set_stability` takes one matrix.
`benchmarks/cluster/submit_equal_time_null.sh` submits the shuffled-label runs (Lite splits), real labels included: a
wall-clock budget compares only fits made on the same machines. `labels_and_probabilities` scores a `OneVsRestRules` model with one pass of `predict_proba`, and
`OneVsRestRules` gets a wittgenstein member's probabilities from `ruleset_probabilities`: the library's own
numbers (mean smoothed class frequencies of the covering rules, the uncovered frequencies otherwise), bit for
bit, with one vectorised mask per rule instead of the library's per-row slicing (3.6 s against 0.02 s on heloc's
test fold, and charged when RIPPER validates). The members stay plain wittgenstein objects, because
`as_rule_classifier` recognises them by module. One-shot learners that stop themselves (EBM, Mine+Search;
decided with the user on 2026-12-11) are told the time left less a reserve of 5% of T (`time_limit`), as
AutoGluon tells a model in TabArena, so that a fit started within T returns within it; with under
`MIN_TIME_LEFT` left, or past T, a fit gets its own limit, T less the reserve. The cut stays at
`cut_seconds(T, True)`, whatever the limit. The one configuration per search that the time left shortened
(`shortened`) is fitted again under its own limit after the search, as phase `own_limit`. `best_of_first` reads
that fit in its place, and `random_search` also keeps the best-so-far models of the first `min_configs`
configurations, so the TabArena column's model is always there for its report. With this rule, reading a shorter
budget back is exact only for the other learners. `EbmTimeLimit` starts its clock when it is made, right
before the fit, not at the first boosting step as AutoGluon's does, so binning is inside the limit.
`run_equal_time_unit` builds the learner once before any clock, so the import of its libraries (about 1 s for
interpret, in every fresh process under `--isolate`) is not charged. EBM runs as TabArena's AutoGluon wrapper
runs it (one outer bag, boosting stopped at the limit by a callback); interpret starts a `SharedMemoryManager`
process for that callback, which costs about a second per fit by re-importing the main script, so
`_ebm_without_manager` gives it a plain shared-memory block instead. The cut is SIGALRM and lands
between bytecodes: a long native call (saga in `LogisticRegression`) overshoots it, and the overshoot is charged.
Parallel workers on one machine share the grid with `--claim` (an exclusive claim file per unit; a dead
process's claim on the same host is taken over), so concurrency stays constant to the end; a budget in seconds
holds only at the load it was set at, and records keep `load_average`. `--max-splits K` keeps each task's first
K splits, for pilots; `--largest-first` puts the tasks with the most cells first, so a claimed grid ends on
short units. `--isolate` runs every unit in a fresh process (`run_isolated` starts the same command with
`--max-units 1` until one exits with `NOTHING_LEFT` = 3; a crash stops the worker rather than retrying the unit
it held): in the pilot, a process that had run a Bioresponse search ran the genetic learner on heloc 1.13-1.16x
slower afterwards, alone on the machine, with no Python objects left over (native memory state; not pinned
down). Records keep `units_before_in_process`. The pilot's 8 workers on the M1 Max's 8 performance cores also
showed that past 8 runnable processes macOS rotates all of them through the efficiency cores (10 processes:
1.47x each, CPU/wall still 1.0).
FERL and DeepFERL are sized on their rule forms, like trees: every node FERL's soft mode
votes with is a rule (its own counter, kept in `size.extra` as `leaves` and `path_tests`,
counted only leaves) and the tests of one feature along a path are one condition.

`DeepFERL` ports `LearnedFuzzyTree` from `../fuzzy_greedy_tree` (FERL-deep in
that paper). `tests/test_ferl_deep.py` pins its trees and predictions against
a golden fixture, and runs a live bit-for-bit comparison when that checkout exists.
`tests/test_ferl_evidence.py` pins `FERL.predict_ds` to outputs recorded before
the combination rules moved into `_evidence.py`. Keep both pins passing.

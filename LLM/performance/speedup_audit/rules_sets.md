# rules_sets

All three files were read in full. Timings are from `speedup/bgpy` (efficiency cores, one thread, shared with
other jobs): only shares and CPU-time ratios are usable, and every ratio below is "efficiency cores,
provisional". Scripts are in `speedup/profiles/rules_sets_*.py`; each
prints the equality check it relies on (`np.array_equal`) before any timing. Commands are written as
`bgpy profiles/<script> <args>`, run from `speedup/`.

## Who calls these files on the clock (caller map)

- **Genetic classifier, as the benchmark builds it** (`_ga_build`: no `linguistic_variables`, so the partitions
  are optimized, `lvs is None`). Every candidate goes through `FitRuleBase._array_score`
  (`evolutionary_fit.py:2624`). With more features than `1.5 * nAnts` (35 of the 38 tasks at the default 4
  antecedents) it calls `rules._used_antecedents_memberships` (`rules.py:491` ->
  `fuzzyVariable.compute_memberships` -> `trapezoidal_membership`) and then `rules._gather_firing_from_arrays` ->
  `_gather_firing_from_conditions` (`rules.py:371`). On heloc these two are **55% of the fit**
  (`bgpy profiles/rules_sets_ga_train.py heloc 12`: 37.1% + 18.0% cumulative). This is the hot path of this area.
- **Genetic classifier, finalization and prediction** (once per fit, and once per incumbent in the anytime
  run): the object path, `MasterRuleBase.compute_firing_strengths` -> `_loop_rule_firing`. Grid record:
  finalizing all checkpoints takes at most 19.2 s of 600 s (3%).
- **Mine+Search** (`classifiers.py`): fuzzifies its selected features (at most 16) once per fit and once per
  predict through `fuzzyVariable.__call__`, and fires with its own `_fuzzy_association.rule_firing`, not through
  `MasterRuleBase`. `utils.construct_partitions` runs once per fit on the selected features;
  `utils.detect_categorical_mask` runs on all features when the mutual-information selector is used
  (`classifiers.py:344`).
- **FERL** (`ferl.py:659`): `utils.construct_partitions` over all features once per fit, then
  `fuzzy_set.membership` per (feature, term) into its own cache (`ferl.py:486`), without the variable's domain clip.
- **Rule forms, reports, evidence** (`rule_import`, `rule_protocol`): `MasterRuleBase.compute_firing_strengths`
  on imported models; sparse rules through `_sparse_rule_firing`. Off the benchmark's clock (about 0.2 s per
  report, 2.0-2.3 s per evidence run, `lite_timings.txt`).

## ex_fuzzy/rules.py (2864 lines)

Checked: all six categories. Read in full: every function and class of the file (the gather kernels
`_gather_rule_firing`, `pack_membership_table*`, `_gather_firing_from_arrays`, `_gather_from_packed`,
`_gather_firing_from_conditions`, `_sparse_rule_plan`, `_sparse_rule_firing`; `RuleSimple`, `SparseRule`,
`_SparseAntecedents`; `RuleBase` and its T1/T2/GT2 subclasses; `MasterRuleBase`; `construct_rule_base`,
`list_rules_to_matrix`, `generate_rule_string`, `antecedent_text`, `rule_conditions`).

Hot paths: per candidate of the genetic search, one fuzzification of the used features and one firing matrix
`(n samples, R rules)` (`_gather_firing_from_conditions`: block copy of the memberships, `np.take` of
`n x R x slots` values, `np.prod` over the slot axis). Per prediction or evaluation call on a fitted model: two
Python scans of `R x d` antecedent codes, one fuzzification of every term of every used feature, a Python loop
over rules with a scratch copy per condition (dense rules) or one `take` + `reduceat` (sparse rules), then
`n x R` association degrees, `argmax` and `max`.

### RULES-01: Fire the genetic search's candidates with slot-by-slot products instead of pack + take + prod
- Where: `rules.py:371` `_gather_firing_from_conditions` (lines 399-437: `blocks()` at 421, the `np.take` +
  `np.prod(axis=2)` at 436); reached from `_gather_firing_from_arrays` (`rules.py:256`), called once per candidate
  by `_array_fitness.firing_strengths`.
- Now: for each block of samples the memberships of all terms of all used features are copied into a table
  (`blocks()`, a second copy of what `_term_memberships` just stacked), then `np.take` gathers
  `n x R x width` values (R rules, width = `nAnts` slots; padding gathers a column of ones) and `np.prod`
  reduces the length-`width` axis. Cost: 2 copies of `n x T` (T terms of the used features), a gather of
  `n x R x width` and a reduction with a 4-element inner loop.
- Change: for each rule take the term arrays of its conditions (contiguous rows of the per-feature `(L, n)`
  arrays that `_term_memberships` returns) and multiply them left to right in blocks of about 8,192 samples:
  `np.multiply(t0[s:e], t1[s:e], out=acc)`, `np.multiply(acc, t2[s:e], out=acc)`, ..., `result[s:e, r] = acc`;
  a rule with one condition copies its term, a rule without conditions gets 0. No table, no `take`, no padding
  column. Keep the same `None` returns for unsupported inputs. The packed case (fixed partitions) can read
  table columns the same way, better from a term-major `(T, n)` table; the dense route of narrow data
  (`_gather_from_packed`, `rules.py:310`, features <= 1.5 x nAnts) can take the same kernel, since leaving out
  the don't-care ones is exact (not measured on narrow data).
- Class: bit-identical. `np.prod` over the slot axis multiplies left to right (the invariant the sparse
  `reduceat` firing and the PyTorch objective already rely on, `LLM/DEVELOPMENT.md`), the padding multiplies by
  exactly 1.0, and the result is the same C-contiguous `(n, R)` float64 array, so every later sum sees the same
  layout. Confirmed with `np.array_equal` and with complete seeded fits.
- Evidence: measured.
  - Share: `bgpy profiles/rules_sets_ga_train.py heloc 12` (5,577 x 23): `_gather_firing_from_arrays` 37.1%
    cumulative of the fit (`take` 12.4% and `blocks` 8.9% own time, plus the `np.prod` part of the 14.3% in
    `ufunc.reduce`).
  - Kernel: `bgpy profiles/rules_sets_kernels.py <n> <d>`, gather part alone, library -> slot products, all
    `np.array_equal`: 11.2-11.8 ms -> 1.3-1.6 ms at 5,577 x 23; 476 ms -> 39 ms at 80,000 x 10; 284 ms -> 21 ms
    at 40,533 x 170.
  - Complete seeded fits, kernel patched at run time (variant `slots`),
    `bgpy profiles/rules_sets_fit_ab.py <task> <n_gen> <variants>`: CPU-time ratio library / patched, with
    identical rules, predictions, probabilities and every objective value the array evaluator returned:
    heloc, 15 generations (256 values): 1.43x, 1.67x, 1.56x in three runs; GiveMeSomeCredit 80,000 x 12:
    1.77x (30 values), 1.82x (51 values); hiva_agnostic 2,050 x 1,617 (73 values): 1.20x.
- Matters when: every genetic fit with optimized partitions and more than 6 features: the benchmark's
  `exfuzzy-ga` on 35 of 38 tasks, most on the long tasks (0.6-1.7 s per generation on SDSS17,
  GiveMeSomeCredit, airline, APSFailure in `lite_timings.txt`). Less on very wide tasks, where decoding 1,600+
  partitions per candidate (`evolutionary_fit._decode_antecedents`, another area) dominates.
- Effort / risk: S-M. The reduction order is the whole exactness argument: keep one accumulator multiplied in
  feature order. Interval Type-2 (`tail == (2,)`) works the same on `(n, 2)` slices but was not measured. The
  streamed route (`_streamed_fitness`) and the fit-local firing cache call the same function and must keep
  agreeing (`tests/test_sparse_genetic.py`, `tests/test_streamed_fitness.py`, `tests/test_array_evaluation.py`).
- Verify: `np.array_equal` against the current function on random `_ConditionRows` (T1 and T2, rules of 0..width
  conditions, C and strided inputs); then `benchmarks/benchmark_evaluator_variants.py`, which refuses timings
  unless fitness, chromosome, rule scores and predictions are identical.

### RULES-02: Fuzzify only the (feature, term) pairs a candidate's rules read, not every term of every used feature
- Where: `rules.py:491` `_used_antecedents_memberships` (called per candidate from
  `evolutionary_fit.py:2662`), which calls `fuzzyVariable.compute_memberships` (`fuzzy_sets.py:1646`).
- Now: every used feature gets all its L terms evaluated: `used features x L` trapezoids of n samples per
  candidate, plus one `np.clip` to the domain and one stacking copy per feature. A candidate has at most
  `nRules x nAnts` conditions (120 by default; 75-81 after decoding in my samples), so on wide data most
  evaluated terms are never read: 61 used features x 3 terms = 183 trapezoids for 75 conditions at 170 features.
- Change: evaluate a term when a rule first reads it (a per-candidate dict keyed by `(feature, code)`), for
  variables without ordinal or compound conditions (those need all terms for their bounded sums: keep the
  current call for them). With RULES-01 the firing reads single terms, so nothing needs the stacked array.
- Class: bit-identical. The same `membership` call on the same clipped column gives the same floats; the terms
  left out were never read.
- Evidence: measured, complete seeded fits (variant `terms` = RULES-01 + this, library memberships and clip
  unchanged), `bgpy profiles/rules_sets_fit_ab.py <task> <n_gen> library,slots,terms,terms_noclip,lazy`,
  identical objective values, rules, predictions and probabilities: heloc 1.86x against 1.56x for RULES-01
  alone in the same run; GiveMeSomeCredit 1.98x against 1.82x. hiva_agnostic was measured only with all of
  RULES-02 + SETS-01 + SETS-02 (`lazy`): 1.16x against 1.20x, i.e. no gain there (its candidates use about one
  term per feature and decoding dominates).
- Matters when: genetic fits with optimized partitions; the saving grows with terms per variable
  (`n_linguistic_variables` 4-5 in the search space) and with features per condition.
- Effort / risk: S. Ordinal/compound variables must keep the full evaluation.
- Verify: as RULES-01 (objective values of complete seeded fits).

### RULES-03: One slot-product kernel for inference; today dense rules loop in Python and sparse rules pay more
- Where: `rules.py:2286` `_firing_from_truth` -> `rules.py:137` `_gather_rule_firing` (returns None unless the
  bases are `RuleBaseT2`, line 149) -> `rules.py:1419` `compute_rule_antecedent_memberships` ->
  `rules.py:565` `_sparse_rule_plan` (None unless every rule is a `SparseRule`, line 571) ->
  `rules.py:1387` `_loop_rule_firing`; sparse rules: `rules.py:580` `_sparse_rule_firing`.
- Now: the answer to "do prediction and evaluation on a fitted model use the array kernel": **no** for dense
  Type-1 rules, which is every fitted genetic model and Mine+Search's exported rule base. Each rule copies its
  k condition columns into a scratch `(n, k)` array and calls `np.prod(axis=1)`; the per-class results are then
  concatenated (`rules.py:2305`, one more `n x R` copy). Dense interval Type-2 rules with the product take
  `_gather_firing_from_arrays` over the full feature axis (`R x d` gathered values per sample). Sparse rules
  (large imports, `rule_format='auto'`) take `_sparse_rule_firing`: a transposed copy of all terms of the used
  features into a table (lines 613-617), `np.take` of `n x conditions` and `reduceat` (624).
  `evalRuleBase` and `_fitness.score_rulebase` call the same `compute_firing_strengths`.
- Change: one kernel for every rule format: the conditions once per call (`rule_condition_arrays` works for
  dense rules too), then RULES-01's slot products (product or minimum, no modifiers), written straight into the
  `(n, R)` result across rule bases, reading only the terms some rule uses. Rules with modifiers, custom
  t-norms and general Type-2 keep the loop. Routing dense rules through the existing `_sparse_rule_firing`
  is **not** the fix: it is exact but slower than the loop on narrow data (below).
- Class: bit-identical for the product and the minimum (left-to-right products; min is order-safe). Type-1 and
  Type-2 winning-rule inference has no float sum after the firing (products, `max`, `argmax`, comparisons).
  General Type-2 sums over alpha cuts (`_alpha_reduction`, `rules.py:1853`) and its `scaled=True` default
  sums rows (`rules.py:1466`): leave it on the loop.
- Evidence: measured, every alternative `np.array_equal` to the library.
  - Hand-built base, 30 rules, 78 conditions, 5,000 x 20 (`bgpy profiles/rules_sets_predict_paths.py 5000 20 30
    10`): firing is 46.3% of `winning_rule_predict` cumulative; given the memberships, object loop 6.22 ms |
    `_sparse_rule_firing` on the same rules 11.00 ms | slot products 0.78 ms.
  - Fitted genetic model, 6 rules (`bgpy profiles/rules_sets_predict_ga.py 8`): `_firing_from_truth` 23.4% of
    `predict`, fuzzification 47.7%.
  - Imports (`bgpy profiles/rules_sets_import.py tree|forest|ferl`, 5,000 x 20; slot firing including the
    memberships of the terms it reads): tree, 64 rules: library 38.4 ms | slot 18.0 ms. Forest, 1,600 rules,
    8,658 conditions: dense rules (as imported) 684 ms | the same rules in sparse format 2,475 ms | slot
    381 ms. FERL rule form, 14 rules of ramp sets: 10.4 ms | 2.9 ms.
- Matters when: prediction, finalization of every incumbent, `rule_report`/`rule_evidence`/stability on
  native and imported models. On the benchmark's clock it is bounded by the grid record (finalization at most
  3% of 600 s); off the clock it is the cost of every report on a large import, where the sparse format that
  `'auto'` picks is the slowest of the three.
- Effort / risk: M; the T2 gather (`_gather_rule_firing`) and `_sparse_rule_firing` could then go, each after
  its own parity run (`tests/test_sparse_rules*.py`, `tests/test_ferl_rule_form.py`).
- Verify: `np.array_equal(compute_firing_strengths(X))` before/after on T1/T2, dense/sparse, prod/min, empty
  rule bases, rules without conditions, blocked and unblocked.

### RULES-04: Finalization fuzzifies every feature although the rules use a few
- Where: `rules.py:451` `compute_antecedents_memberships` (line 481 `np.array(x)` also copies X), called by
  `evolutionary_fit.py:803` (`_finalized_rule_base`) and `_fitness.py:461`, `_fitness.py:517`.
- Now: `d x L` membership arrays of n samples for each finalized model (each incumbent of the anytime run)
  and an `n x d x L x 8` byte peak. The rule base then reads only the features it uses, which
  `rules._used_antecedents_memberships` (`rules.py:491`) already computes.
- Change: pass `_used_antecedents_memberships(antecedents, X, _used_feature_mask(rules, d))` as the
  precomputed truth (the decoded rule base has at most `nRules x nAnts` used features before pruning); replace
  `np.array(x)` by `np.asarray`.
- Class: bit-identical: the same arrays for the features that are read; the others are never indexed
  (`same firing from either truth: True`).
- Evidence: measured. `bgpy profiles/rules_sets_finalize.py hiva_agnostic 2` (2,050 x 1,617,
  `record_incumbents`): `compute_antecedents_memberships` is 0.664 s of the 1.291 s in `_finalized_rule_base`
  (51%). `bgpy profiles/rules_sets_misc.py finalize <n> <d>`, 8 rules: all features 259 ms and 158 MiB against
  30 ms for the 20 used ones at 40,533 x 170; 228 ms and 81 MiB against 4.7 ms at 2,000 x 1,776. Grid record:
  finalization is 8.4 s for 30 checkpoints on APSFailure and 4.2 s for 48 on Bioresponse.
- Matters when: genetic anytime runs on wide data (`record_incumbents`), about 1% of the budget there.
- Effort / risk: S; pruning removes rules after the truth is computed, which only shrinks the used set.
- Verify: identical `rule_base` and `performance` of a seeded fit; `finalize_seconds` of `incumbents_`.

### RULES-05: `R x d` Python scans of the antecedents on every inference call
- Where: `rules.py:540` `_used_feature_mask` (called from `rules.py:2197` on every
  `compute_firing_strengths`), `rules.py:503` `_rule_items` (per rule from `_loop_rule_firing` line 1390, again
  for every block of `_blocked_firing`, `rules.py:2265`), and `get_rules()` rebuilt 3-5 times per prediction
  (`rules.py:2407`, `2197`, `2210`, `2237`).
- Now: dense rules are scanned code by code in Python, `R x d` iterations twice per call (mask, then items),
  independent of n.
- Change: compute both from one integer matrix per call (`np.asarray([rule.antecedents ...])`,
  `np.nonzero(matrix >= 0)`), or keep each dense rule's `(features, codes)` and invalidate it in `__setitem__`
  and on assignment of `antecedents`; build the list of rules once per call and plan once per `_blocked_firing`
  (as the sparse plan already is, `_sparse_plan_scope`).
- Class: bit-identical (index bookkeeping only).
- Evidence: measured. `bgpy profiles/rules_sets_predict_paths.py 500 1700 30 5`: `_used_feature_mask` 21.6% and
  `_rule_items` 21.3% of `winning_rule_predict` (3.5 ms each of 13.8 ms); `bgpy profiles/rules_sets_misc.py
  identity`: 26.8 ms per `_used_feature_mask` call for 200 dense rules over 2,000 features. At 20 features it
  is 0.11 ms of 11.8 ms.
- Matters when: wide data and calls on few samples (validation of each incumbent, permutation tests and
  stability reports, which predict many times); a dense import with thousands of rules and several blocks.
- Effort / risk: S; a cache on a mutable rule (`rule.antecedents[i] = v` in place) can go stale: prefer the
  per-call matrix.
- Verify: same masks and items; time `compute_firing_strengths` on 500 x 1,700.

### RULES-06: Rule text rebuilds the list of all term names for every condition
- Where: `rules.py:789` `antecedent_text` and `rules.py:2807` `generate_rule_string` call
  `fs.condition_label` (`fuzzy_sets.py:1168`), which calls `linguistic_variable_names()` (`fuzzy_sets.py:1633`)
  or `condition_names()` (`fuzzy_sets.py:1593`).
- Now: `O(conditions x L)` name fetches; exact imports have hundreds of interval terms per variable.
- Change: `variable.linguistic_variables[code].name` for a variable without extra conditions; for ordinal or
  compound variables decode the one code (`variable.condition(code)`) instead of naming every condition.
- Class: bit-identical text.
- Evidence: measured. `bgpy profiles/rules_sets_misc.py text` (imported forest, 1,600 rules, 8,377 conditions,
  149 terms per variable on average): `antecedent_text` of all rules 100.6 ms -> 9.7 ms, same strings;
  `print_rules(return_rules=True)` 116.9 ms.
- Matters when: `rule_report` (one text per rule), `print_rules`, `save_rule_classifier` of large imports; a
  part of the 0.2 s per report in the grid record. Off the clock.
- Effort / risk: S.
- Verify: equal strings on variables with and without ordinal/compound conditions.

### RULES-07: `_winning_rules` reads the association matrix twice
- Where: `rules.py:2334-2336` (`np.argmax` then `np.max` over the same `(n, R)` array).
- Change: `winners = argmax(...)`; `degrees = association[np.arange(n), winners]`.
- Class: bit-identical: the value at the first maximum is the maximum (with a NaN in a row both forms give
  NaN at the NaN's index).
- Evidence: measured. `bgpy profiles/rules_sets_predict_paths.py 5000 20 30 10`: 0.95 ms -> 0.65 ms of a
  13.8 ms prediction, equal outputs.
- Matters when: every prediction; about 2% of one.
- Effort / risk: S.
- Verify: `np.array_equal` of both outputs.

### RULES-08: A deep copy of a `MasterRuleBase` stops sharing memberships between its rule bases
- Where: `rules.py:1680` `RuleBase.copy` (line 1689 deep-copies the antecedents per rule base), used by
  `rules.py:2684` `MasterRuleBase.copy`; `rules.py:2186` `_shared_used_features` then returns None because
  `base.antecedents is not self.antecedents` (line 2192).
- Now: after `copy(deep=True)` every class's rule base holds its own copy of the d fuzzy variables (K copies),
  and inference fuzzifies once per class.
- Change: copy the antecedents once in `MasterRuleBase.copy` and give the same list to every rule base.
- Class: bit-identical predictions.
- Evidence: measured. `bgpy profiles/rules_sets_misc.py copy` (3 classes, 30 rules, 5,000 x 20): the copy does
  not share (`_shared_used_features() is None`), equal predictions, 9.47 ms -> 14.94 ms CPU per prediction.
- Matters when: user code that copies models; nothing in the library or the benchmark calls it.
- Effort / risk: S.
- Verify: `copied._shared_used_features() is not None`; equal predictions.

### RULES-09: Rule identity and duplicate removal cost `O(R x d)` for sparse rules
- Where: `rules.py:1050` `_SparseAntecedents.__hash__` (builds the dense tuple of d codes once per rule),
  `rules.py:981` `RuleSimple._identity` (a new `tuple(self.antecedents)` on every hash and comparison),
  `rules.py:1317` `delete_rule_duplicates` (every `RuleBase` constructor), `rule_mixture.rule_keys`.
- Change: hash the conditions for both formats (`hash((n_features, features, codes))`, the dense rule deriving
  its `(features, codes)`), and compare sparse with dense on that form. Both formats must change together so
  that a sparse rule still equals and hashes as its dense twin.
- Class: bit-identical models (same equality classes, same first-occurrence order); hash values differ, which
  nothing stores.
- Evidence: measured. `bgpy profiles/rules_sets_misc.py identity`: 4,000 sparse rules over 2,000 features hash
  in 68 ms through the dense tuple and 1.9 ms through their conditions (construction and deduplication of the
  base: 250 ms in all).
- Matters when: importing ensembles of thousands of rules over thousands of features. Small.
- Effort / risk: M; the invariant "sparse equals dense" is tested and `mixture.rule_keys_` compares stored keys.
- Verify: the equality/hash tests; time the construction of a 4,000-rule sparse base.

### RULES-10: Crisp rule bases multiply 0.0/1.0 floats (unmeasured)
- Where: `fuzzy_sets.py:1667-1674` (interval memberships as float64) feeding `rules.py:580`
  `_sparse_rule_firing` / `rules.py:1387` `_loop_rule_firing`.
- Now: an exact import (every term an `intervalFS`) holds each membership and each gathered condition as 8
  bytes and multiplies them.
- Change: when every term a rule base reads is an `intervalFS` and the t-norm is the product or the minimum,
  keep the memberships as booleans, AND each rule's conditions, and convert the `(n, R)` result to float once.
- Class: bit-identical (products and minima of 0.0/1.0 are the AND; the output is the same 0.0/1.0 array).
- Evidence: code reading only; unconfirmed. In the forest profile above `ufunc.reduce` (the products) is 25.5%
  and `astype` 4.8% of a prediction.
- Matters when: reports and evidence on imported trees, forests and rule lists (off the clock).
- Effort / risk: S-M after RULES-03.
- Verify: `np.array_equal` with the float firing; time the forest import.

### RULES-11: Complexity traps and small wastes on cold paths
- Each exact (bit-identical unless said), code reading only, effort S:
  - `rules.py:1277` `remove_rules`: `ix not in delete_list` on a list, `O(R x deleted)`; use a set.
  - `rules.py:2086` `get_consequents`: `sum(list_of_lists, [])` is quadratic in the classes and runs on every
    prediction (`_winning_consequents`, `rules.py:2438`); `np.repeat(np.arange(K), sizes)`.
  - `rules.py:2436` `_winning_consequents(out_class_names=True)`: `np.array(table[winners].tolist())`, a Python
    object per sample.
  - `rules.py:1285` `get_rulebase_matrix`, `rules.py:2767` `list_rules_to_matrix`, `rules.py:161-163`
    `_gather_rule_firing`: read `rule.antecedents` per rule, which a `SparseRule` rebuilds as a dense list on
    every access (`rules.py:1129`): `O(R x d)` per call.
  - `rules.py:1448` allocates the zero `(n, R)` result that line 1460 discards when the sparse firing succeeds;
    `rules.py:594` zero-fills a result that line 626 overwrites whole.
  - `rules.py:1466-1476` (`scaled=True`): the row sums are computed twice, once for the mask and once for the
    division. Reusing the first needs the same row layout for both sums: check with `np.array_equal` before
    calling it bit-identical. General Type-2 and explicit `scaled` calls only.
  - `rules.py:1502-1506` `print_rules`, `rules.py:1638-1641` `__str__`: string `+=` in loops; join a list.
  - `rules.py:1655` `RuleBase.__hash__` builds the whole text of the rule base.
  - `rules.py:1770` `RuleBaseT2.inference`: a Python loop over samples calling the Karnik-Mendel centroid
    (regression with Type-2 sets only; the one loop here that a compiled kernel would fix, category 3).
  - Memory: `rules.py:613` holds `n x T` floats for all terms of the used features of a sparse base; bounded
    only when called through `MasterRuleBase` (`_block_rows`, `FIRING_BLOCK_BYTES`), not when a `RuleBase` is
    called directly.
- Matters when: printing, persistence and matrices of large imported models; none on the benchmark's clock.

Nothing found (rules.py):
- Compiled (3): after RULES-01/03 the firing is `R x slots` contiguous multiplies per block; no loop is left
  that only a compiled kernel would fix, except `RuleBaseT2.inference` (RULES-11).
- Parallel (4): blocks of samples in `_blocked_firing` (`rules.py:2265`) and in the slot products are
  independent and NumPy releases the GIL in the ufuncs, so threads could fire blocks concurrently; what blocks
  it is the per-base `_sparse_plan_scope` state and, for the search, the fit-local caches that threads disable
  (C04 in `SPEED_UP_REVIEW.md`). Not proposed: the benchmark runs one thread per unit.
- Numerics-changing (5): nothing proposed in this file; see SETS-07 for float32.
- Startup (6): `rules.py` imports only numpy, `fuzzy_sets` and `centroid`; its import cost is `fuzzy_sets`'s
  pandas (SETS-04).
- Caching (2): prediction keeps nothing between calls by design (the firing cache is a private scope for
  finalization, `rules.py:2147`); the repeated work between `predict` and `predict_proba` is in the callers
  (cross-area notes).

## ex_fuzzy/fuzzy_sets.py (1884 lines)

Checked: all six categories. Read in full: `trapezoidal_membership`, `_gaussian2`, every set class (`FS`,
`triangularFS`, `categoricalFS`, `intervalFS`, `rampFS`, `supportFS`, `productFS`, `IVFS`, `categoricalIVFS`,
`GT2`, `gaussianIVFS`, `gaussianFS`), the ordinal/compound helpers, `enable_conditions`, and `fuzzyVariable`
(`compute_memberships`, `_term_memberships`, `condition_*`, `validate`).

Hot paths: `fuzzyVariable._term_memberships` once per used feature per candidate of the genetic search (one
`np.clip`, L calls of `trapezoidal_membership`, one stacking copy), and once per used feature per prediction
call. There is no `np.vectorize` and no per-element loop on array inputs; the per-element paths are only for
lists and for a `pd.Series` given to a categorical set. Categorical sets compare with `np.equal` (strings
only if the array itself holds strings).

### SETS-01: `trapezoidal_membership` allocates six arrays per call
- Where: `fuzzy_sets.py:136-144` (`(x - a) / (b - a)`, `(d - x) / (d - c)`, `np.minimum`, `np.clip`).
- Now: six temporaries of n floats per term; 13,635 calls in a 12-generation fit on heloc, 12.7% of the fit
  cumulative (`bgpy profiles/rules_sets_ga_train.py heloc 12`).
- Change: the same operations in place on one output and one scratch array (`np.subtract(x, a, out=o)`,
  `np.divide(o, b - a, out=o)`, `np.subtract(d, x, out=s)`, `np.divide(s, d - c, out=s)`,
  `np.minimum(o, s, out=o)`, `np.clip(o, 0, 1, out=o)`) for float ndarray inputs, through an optional `out=`;
  other inputs keep the current code. This is not A05 (one broadcast expression over all terms of a variable,
  rejected): the per-term formula and call stay.
- Class: bit-identical (the same ufuncs on the same operands in the same order).
- Evidence: measured. `bgpy profiles/rules_sets_trapezoid.py <n>` (CPU time, `np.array_equal` for shouldered and
  inner terms): 40 us -> 35 us per term at 5,577 samples (1.15x), 470 us -> 325 us at 80,000 (1.45x). In
  complete fits, on top of RULES-01/02 and SETS-02, the gain is within the noise: heloc 1.91x -> 2.01x,
  GiveMeSomeCredit 2.06x -> 2.00x (`profiles/rules_sets_fit_ab.py`, variants `terms_noclip` and `lazy`).
- Matters when: long data (the allocation of n-sized temporaries); genetic candidates, FERL's membership cache
  (`ferl.py:486`, `d x L` calls per fit), every prediction.
- Effort / risk: S.
- Verify: `np.array_equal` for random parameters including `a == b`, `c == d`, `a == d`; time 10^5 calls.

### SETS-02: `_term_memberships` clips to the domain and stacks on every call
- Where: `fuzzy_sets.py:1677-1684` (`np.clip(x, domain[0], domain[1])`, the list of per-term arrays,
  `np.array(res)`); the same clip in `rules.py:226-228`.
- Now: one clipped copy of the column and one `(L, n)` stacking copy per used feature per call. During a
  genetic fit the domain is the training column's own minimum and maximum
  (`evolutionary_fit._decode_antecedents`), so the clip returns the column unchanged for every candidate
  (`domain clip leaves the training data unchanged: True`, `profiles/rules_sets_kernels.py`). The clip does one
  useful thing: it turns the strided column of the C-ordered X into a contiguous array for the trapezoids.
- Change: (a) evaluate each term straight into a preallocated `(L, n)` array with SETS-01's `out=`, or return
  single terms to a caller that reads single terms (RULES-02); (b) let a caller that has checked, once per fit,
  that its columns lie inside the domain pass contiguous columns and skip the clip (the genetic problem would
  keep one column-major copy of X, `n x d x 8` bytes, a row-dependent state for `_forget_row_state`).
- Class: bit-identical, with one caveat for (b): `np.clip` can change the sign of a zero when the bound is a
  zero of the other sign; the sign of a zero changes no comparison, product magnitude or sum, so no model
  changes, but the test should say so.
- Evidence: measured. `bgpy profiles/rules_sets_trapezoid.py <n>`, `_term_memberships` of a 3-term variable on a
  strided column: library 157 us | in place with the clip 129 us (1.21x) | no clip on a contiguous column
  110 us (1.42x) at 5,577 samples; 2,456 us | 1,419 us (1.73x) | 992 us (2.48x) at 80,000, where the clip and
  the stack are 43% of the library call. Skipping the clip while still reading the strided column is slower
  than the library (0.81-0.97x). In complete fits (b) adds 1.86x -> 1.91x on heloc and 1.98x -> 2.06x on
  GiveMeSomeCredit on top of RULES-01/02 (`profiles/rules_sets_fit_ab.py`, `terms` against `terms_noclip`).
- Matters when: as SETS-01; prediction can use (a) only (new data can lie outside the domain).
- Effort / risk: S for (a); M for (b) (a second copy of X and its bookkeeping, for a few percent).
- Verify: objective values of a seeded fit; `np.array_equal` of the memberships.

### SETS-03: Interval variables rebuild their bound arrays and compare every term on every call
- Where: `fuzzy_sets.py:1667-1674` (the crisp-interval path of `_term_memberships`).
- Now: every call tests `type(fuzzy_set) is intervalFS` for all L terms and builds two arrays of L bounds with
  Python loops, then compares all L terms (an `(L, n)` boolean, an `astype(float)` copy), read by a rule or
  not; blocked firing (`rules.py:2265`) repeats it per block and per used feature.
- Change: keep `(lows, highs)` on the variable (invalidated by `append`/`__setitem__`); with RULES-03, compare
  only the terms some rule reads.
- Class: bit-identical (0.0/1.0 values).
- Evidence: measured share. `bgpy profiles/rules_sets_import.py forest`: `_term_memberships` 16.1% own time and
  21.7% cumulative of a prediction (2,987 terms over 20 variables, 80 calls); `tree`: 12.7% and 19.9%.
- Matters when: `rule_report`, `rule_evidence` and predictions of imported tree models (off the clock).
- Effort / risk: S; a cache on a mutable variable must be invalidated.
- Verify: equal memberships; time `compute_firing_strengths` of an imported forest.

### SETS-04: `pandas` is imported for three `isinstance` checks
- Where: `fuzzy_sets.py:24` (`import pandas as pd`), used at lines 145, 319, 749.
- Now: `import ex_fuzzy.fuzzy_sets` spends 86% of its time importing pandas
  (`bgpy -X importtime -c "import ex_fuzzy.fuzzy_sets"`: 0.90 s of 1.04 s).
- Change: test `type(x).__module__.startswith('pandas')` or import pandas inside the three branches, as the
  module already does for torch (`_is_torch_tensor`).
- Class: bit-identical.
- Evidence: measured (command above).
- Matters when: cold starts of processes that do not otherwise import pandas. The benchmark harness imports
  pandas itself and builds learners before the clock starts, so nothing there.
- Effort / risk: S.
- Verify: `-X importtime`; the pandas Series tests of the membership functions.

### SETS-05: Per-call overheads of interval Type-2, categorical-on-Series and product sets
- Where / Now / Change, code reading only, each bit-identical, effort S:
  - `fuzzy_sets.py:686-690` `IVFS.membership`: two trapezoids, a multiplication by `lower_height` even when it
    is 1.0, and `np.stack` into `(n, 2)`. Write both into one preallocated `(n, 2)` array and skip the
    multiplication when the height is 1.0 (`x * 1.0` is exact).
  - `fuzzy_sets.py:320`, `750` categorical sets on a `pd.Series`: `x.apply(lambda ...)` per element; use
    `(x == category)`.
  - `fuzzy_sets.py:588-596` `productFS.membership`: `np.asarray(value, dtype=float)` and a new array per factor;
    multiply in place after the first factor (the same left-to-right products).
  - `fuzzy_sets.py:1168-1173`, `1593-1603`, `1626-1633`: `condition_label`, `condition_names` and
    `linguistic_variable_names` build a list of every name per call (measured in RULES-06).
- Matters when: Type-2 models and FERL rule forms; none of the benchmark's timed paths.

### SETS-06: General Type-2 sets: per-alpha loops and repeated secondary memberships
- Where: `fuzzy_sets.py:828-852` `GT2.__init__`; `fuzzy_sets.py:865-880` `GT2.membership`.
- Now: the constructor recomputes `fs.membership(self.sample_unit_domain)` for each of the 6 alpha cuts for
  every domain point, with two `np.argwhere` each. `membership` copies x (`np.array`), then per alpha cut does
  a fancy index, a reshape and a list append, stacks with `np.array` and returns a `swapaxes` view.
- Change: compute each point's secondary membership once and take the first/last index above each alpha;
  build one `(points, alphas, 2)` table in the constructor and index it once in `membership`.
- Class: the constructor change is bit-identical. For `membership` the values are identical but the result
  becomes C-contiguous instead of a transposed view, and `RuleBaseGT2._alpha_reduction` (`rules.py:1853`) and
  the scaled firing sum over arrays derived from it: **rounding-only** until those sums are shown to see the
  same layout.
- Evidence: code reading only.
- Matters when: general Type-2 models; not in the benchmark.
- Effort / risk: S-M.
- Verify: `np.array_equal` of `compute_firing_strengths` and of predictions on a general Type-2 rule base.

### SETS-07: float32 memberships and firing strengths (changes results; listed, not proposed)
- Where: every membership function (`fuzzy_sets.py:136-148`, `162`) and the firing arrays of `rules.py`.
- Now: float64 throughout; the firing of a candidate moves `n x conditions x 8` bytes.
- Change: evaluate memberships and products in float32.
- Class: **method change**. Rounding differs in every product and sum, near-ties between rules flip, and
  seeded searches diverge (the regression's float32 PyTorch objective is documented as equal only up to
  float32 rounding).
- Evidence: code reading only.
- Matters when: long data, where the firing is memory-bound.
- Effort / risk: L; every parity test of the evaluators would need a tolerance.

Nothing found (fuzzy_sets.py):
- Caching (2): beyond SETS-02/03, memberships of fixed partitions are already cached by their callers
  (`_precomputed_truth`, FERL's `_membership_cache`). A table of memberships per distinct value of a
  low-cardinality column would be exact, but pays only when a column has far fewer distinct values than
  samples (unmeasured, not proposed).
- Compiled (3): the membership functions are whole-array ufunc chains; a compiled trapezoid would fuse six
  passes into one with the same correctly rounded operations, but after RULES-01/02 the fuzzification is too
  small a share of a fit to justify it (SETS-01 at fit level is within the noise).
- Parallel (4): per-feature fuzzification is independent, but each call is short; not proposed.
- Per-call overhead: `_is_torch_tensor` is a type-name comparison (0.2% of the heloc fit); the branching in
  `trapezoidal_membership` is constant per call. `validate` / `_permutation_validation` (1,000 scipy resamples
  per pair of terms) are diagnostics outside every fit.

## ex_fuzzy/utils.py (720 lines)

Checked: all six categories. Read in full: the quantile helpers, `t1_/t2_/gt2_fuzzy_partitions_dataset`,
`detect_categorical_mask`, `construct_partitions`, `construct_breakpoint_partition`,
`construct_crisp_categorical_partition`, `mcc_loss`, `validate_partitions`.

Hot paths: nothing per candidate. `construct_partitions` runs once per fit (FERL: all features; Mine+Search:
the selected features; the genetic classifier calls only `detect_categorical_mask`, once per fit).

### UTILS-01: `detect_categorical_mask` loops over the columns in pandas
- Where: `utils.py:467-485`.
- Now: builds a DataFrame, `infer_objects`, then per column `iloc`, `dropna`, `nunique` (a hash of all n
  values) and a dtype test, for every column, although only whole-numbered columns with at most 5 values can
  be categorical. Called once per fit by FERL (through `construct_partitions`) and the genetic classifier,
  and once per `_feature_scores` call by Mine+Search (`classifiers.py:344`: once per class with
  `feature_selection='per_class'`, on the same X).
- Change: for a numeric ndarray, test `floor(x) == x` per block of columns first and count distinct values
  only for the columns that pass (on a prefix first, to stop early above 5); keep the pandas route for
  object arrays and DataFrames with non-numeric columns.
- Class: bit-identical mask.
- Evidence: measured. `bgpy profiles/rules_sets_partitions.py <n> <d> <kind>`: `detect_categorical_mask` is 61%
  of `construct_partitions` at 2,000 x 1,700 continuous (453 of 745 ms), 70% with half the columns 0/1 (952 of
  1,358 ms), 64% at 80,000 x 10 (139 of 218 ms). An array-only version gave the same mask in 76 ms, 259 ms and
  15 ms.
- Matters when: wide tasks (hiva_agnostic 1,617 and Bioresponse 1,776 features), once per FERL configuration
  and per Mine+Search feature scoring; a few percent of those fits at most (FERL's default fit is about 7 s
  there on the performance cores).
- Effort / risk: S-M; NaN handling, booleans and object columns must match.
- Verify: equal masks on continuous, 0/1, mixed, NaN-holding, boolean and object inputs.

### UTILS-02: Quantiles through `np.nanpercentile(axis=0)`
- Where: `utils.py:121` `compute_quantiles`; also `utils.py:273`; `utils.py:326-327` and `384-385` take
  `np.nanmin` and `np.nanmax` in two more passes.
- Now: `nanpercentile` handles NaN column by column (`apply_along_axis`, one Python call per column: 29% of
  `construct_partitions` at 1,700 features). The learners reject NaN before partitioning.
- Change: `np.percentile` when X has no NaN (one `np.isnan(X).any()`); the minimum and maximum are the 0% and
  100% rows already computed.
- Class: bit-identical: `np.percentile equals np.nanpercentile on NaN-free data: True` (NumPy 2.5.5, the 6
  quantiles of a 3-term partition, three shapes). Reading the domain from the quantile rows needs its own
  `np.array_equal` against `nanmin`/`nanmax` (expected exact: the 0% and 100% quantiles are order statistics).
- Evidence: measured. `bgpy profiles/rules_sets_partitions.py 2000 1700 mixed`: 552 ms -> 257 ms;
  `80000 10 continuous`: 77 ms -> 60 ms.
- Matters when: as UTILS-01, once per fit.
- Effort / risk: S.
- Verify: `np.array_equal` of the partition parameters on data with and without NaN.

### UTILS-03: `import ex_fuzzy.utils` imports scikit-learn's metrics for one helper
- Where: `utils.py:22` (`from . import eval_rules as evr`, used only by `mcc_loss`, `utils.py:679`);
  `eval_rules.py:7` imports `sklearn.metrics`.
- Now: 71% of the import time of `ex_fuzzy.utils` is `sklearn.metrics` and 24% is pandas
  (`bgpy -X importtime -c "import ex_fuzzy.utils"`: 2.64 s and 0.89 s of 3.70 s).
- Change: import `eval_rules` inside `mcc_loss`.
- Class: bit-identical.
- Evidence: measured (command above).
- Matters when: cold starts; not on the benchmark's clock (learners are built before it starts, and the
  estimators import scikit-learn themselves).
- Effort / risk: S.
- Verify: `-X importtime`.

### UTILS-04: Complexity traps (cold)
- `utils.py:565` `construct_partitions`: `precomputed_partitions.pop(0)` per numerical feature when any
  feature is categorical: `O(d^2)` list shifts (1.6 million at 1,776 features, a few ms). Use an iterator.
  Bit-identical. Code reading only.
- `utils.py:422-435` `gt2_fuzzy_partitions_dataset`: one `fs.FS` object per domain point per term per
  variable (`range / 0.01` objects each), each then evaluated 6 times by `GT2.__init__` (SETS-06): time and
  memory grow with `d x L x range x 10^resolution`. General Type-2 only. Code reading only.
- `utils.py:344-352`: `d x L` fuzzy-set objects built one by one; fine at 1,776 x 3 (inside the 31% of
  `construct_partitions` that is not detection).

### UTILS-05: Quantiles from a subsample of long data (changes results; listed, not proposed)
- Where: `utils.py:121`.
- Change: estimate the partition quantiles on a random subsample when n is large.
- Class: **method change** (different partitions, different models; a random draw is added).
- Evidence: code reading only; the quantiles are under 0.1 s at 80,000 x 10, so there is nothing to gain.

Nothing found (utils.py): compiled (3) and parallel (4): the quantile and partition code is array code run
once per fit. Caching (2): the partitions of the same X are rebuilt by every configuration of a search (see
the cross-area note on `ferl.py:659`); inside `utils.py` nothing is computed twice except the min/max of UTILS-02.

## Cross-area notes (other auditors' files; one line each)

- `benchmarks/benchmark_tabarena.py:1203` `labels_and_probabilities` calls `predict` and then `predict_proba`:
  two full inference passes per validation of a genetic model; the label is the argmax of the class beliefs
  `predict_membership_class` already computes (first class on ties, as the winning rule), so one pass serves both.
- `evolutionary_fit.py:73` `_check_no_missing` scans all of X on every predict call (1.6-2.2% of a predict).
- `evolutionary_fit.py:2662-2669`: the call sites of RULES-01/02 and SETS-02(b).
- `classifiers.py:344`: `detect_categorical_mask` per `_feature_scores` call (UTILS-01).
- `ferl.py:659`: every configuration of the equal-time search rebuilds the same partitions for the same X
  (`n_partitions` is the only input that varies).

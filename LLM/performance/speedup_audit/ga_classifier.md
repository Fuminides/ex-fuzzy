# ga_classifier

Status: complete. All measurements were run through `speedup/bgpy` (efficiency cores, one thread; NumPy 2.5.5,
pymoo 0.6.2, Python 3.12.16). Seconds are only usable as shares; every ratio below is "efficiency cores,
provisional". Profiles taken under cProfile overstate code made of many small Python calls (decoding, pymoo)
against code made of a few large NumPy calls.

Scripts and their saved outputs are in `speedup/profiles/`:
`ga_profile.py`, `ga_generations.py`, `ga_proto.py`, `ga_wide.py`, `ga_predict.py`, `ga_t2_denominator.py`,
`ga_t2_denominator2.py`, and the `ga_*.txt` logs.

Symbols: n samples, d features, K classes, R rules (30 in the benchmark), A antecedents per rule (4), T terms per
variable (3), P population (30).

## Findings at a glance

20 findings: 17 bit-identical, 0 rounding-only, 3 method changes (GA-17, GA-19, GA-20).

- Verified by equality on real candidates or tables: GA-01, GA-13 with its parts GA-04, GA-14 and GA-16 (one
  prototype, one measurement: count it once), GA-11, and GA-06 (copies counted).
- Bit-identical by construction but not implemented or not checked end to end ("unconfirmed" in the text): GA-02,
  GA-03 (hit rates measured, speed not), GA-05 part (3), GA-07, GA-08, GA-09, GA-10, GA-12, GA-15, GA-18.
- Overlaps with other areas, for deduplication: GA-13's firing kernel is RULES-01; GA-04 is RULES-02 and SETS-02
  seen from the call site; GA-05 and GA-06 are EVAL-03, EVAL-26 and RULES-04 seen from the anytime path; GA-17 is
  HARN-08. What this file adds to each is stated in the finding.

## Answers to the specific questions

### Which route the benchmark's configuration takes

`_ga_build` (benchmarks/benchmark_tabarena.py:911) builds `BaseFuzzyRulesClassifier(fuzzy_type=t1, nRules=30,
nAnts=4, n_linguistic_variables=3)` without `linguistic_variables`, so the partitions are optimised, and fits with
`pop_size=30`, pymoo, `ds_mode=0`, `time_limit`, `record_incumbents=True`.

- Route: the **scalar array evaluator**, one `FitRuleBase._array_score` call per candidate
  (evolutionary_fit.py:2624). The batched route (C01) is not available: `_can_batch_population`
  (evolutionary_fit.py:2242) requires fixed partitions. The streamed route (C03) needs `batch_size`; the device
  route (D04) needs EvoX on CUDA.
- With d > 6 (`_gathers_conditions`, evolutionary_fit.py:2689: d > 1.5 x nAnts) a candidate is decoded into
  condition rows and fired by `rules._gather_firing_from_conditions` (rules.py:371). With d <= 6 it uses the dense
  packed gather (rules.py:310).
- B02 (genotype score cache) **is active**: `time_limit` and `record_incumbents` do not disable it
  (evolutionary_fit.py:620-623). Measured hit rates: 28% (12 generations at d = 1700), 43-49% over the first
  40-150 generations of credit-g, heloc, diabetes and the 40,000-row shape, about 65% in steady state on
  diabetes (409x8, 1,668 generations). The large tasks reach only 42-919 generations in 600 s (grid record), so
  their rate is in the lower part of that range.
- B04 (firing cache) **is not installed**: it only exists for fixed partitions. With optimised partitions nothing
  is reused between two candidates except whole-genotype hits. This is the main gap: see GA-02, GA-03.
- So the benchmark configuration is on an optimised array route, but outside C01 and B04, and every fresh candidate
  pays decoding, memberships, firing and two dominance passes in full.
- The benchmark's tuning phase samples `nRules` 10-60, `nAnts` 2-6, `n_linguistic_variables` 2-5
  (benchmark_tabarena.py:1088): always Type-1 with optimised partitions, so the same route; only the threshold
  between the dense and the condition-rows gather moves with `nAnts` (d > 3 to d > 9).

### Where one generation's time goes (shares of the search, under cProfile)

| | credit-g 533x20 (16 categorical) | heloc 5577x23 | synthetic 40000x11 | synthetic 2000x1700 |
|---|---|---|---|---|
| command (`bgpy profiles/ga_profile.py ...`) | `credit-g 150` | `heloc 40` | `synth:40000,11,3 8` | `synth:2000,1700,2 12` |
| firing strengths | 23% | 37% | 47% of `_array_score` | under 10% |
| memberships of the used features | 22% | 22% | 11% of `_array_score` | 15% |
| dominance (two passes) | 11% | 12% | 21% of `_array_score` | small |
| decoding partitions (`_decode_antecedents`) | 9.5% | 9.0% | 0.7% | **66%** |
| decoding rules (`decode_rule_arrays`) | 11% | 2.2% | 0.4% | small |
| pymoo operators and loop | about 9% | 1.8% | 0.4% | 5.5% |
| `on_generation` callback | 0.03% | negligible | negligible | negligible |
| finalising the incumbents, share of the whole fit | 9.8% (27 incumbents) | 14.5% (27) | 11.5% (5) | 2.5 s each |
| one finalisation, in candidate evaluations | 12 | 4.4 | 3.6 | 11 |

Without a profiler (`bgpy profiles/ga_generations.py diabetes 70 --window 100`, 409x8, 1668 generations): the
evaluation is 87.7% of a steady-state generation and everything else (pymoo's operators, the loop, the callback)
12.3% (10.9-13.1% across windows).

- pymoo's own operators inside that share (credit-g profile): mating/infill 5.4% of the search (crossover 2.3%,
  mutation 1.2%, repair 0.9%), survival 1.5%, `Population.get`/`set` 5.1% over all callers, duplicate elimination 0
  (it is off), display/termination about 0.
- The checkpoint path proper (`checkpoints > 0`) is not used by the benchmark; the anytime path costs nothing per
  generation (the callback appends two list entries) and pays at the end, in `_finalized_incumbents`: see GA-05.
- Final model construction is the last finalisation (the same function).

### pymoo overhead on small problems

12.3% of a generation at 409x8 without a profiler, about 9% at 533x20, 1.8% at 5577x23 and 0.4% at 40000x11 under
cProfile, 5.5% with 18,970 genes. It never dominates. pymoo's import is charged to the first fit (GA-17, HARN-08).
Nothing exact can be gained inside pymoo short of replacing it (D08), which changes the random stream; the
evidence does not support D08, because the small tasks where pymoo's share is largest are those whose last
incumbent comes long before the budget ends (grid record: at 31-113 s of 600 on website_phishing,
blood-transfusion, diabetes).

### Everything outside the built-in Type-1 objective

- **Type-2** (interval): same scalar array route, B02 active (`bgpy profiles/ga_profile.py diabetes 40 --t2`:
  52.8% hits; `heloc 8 --t2`: 38.8%). Same structure as Type-1: at 5,577 rows firing 42-48% of the fit,
  memberships 14%, dominance 11%, finalisation 10.8%. One Type-2 specific item: GA-11.
- **General Type-2**, and built-in fits with non-numeric labels: `_evaluate` (evolutionary_fit.py:2753-2776) sends
  them to `_evaluate_slow`, the object route, which never consults the genotype cache: GA-12. Not profiled.
- **`ds_mode` 1 and 2**: the scalar array route handles both (`decode_rule_arrays` reads the weights for mode 2,
  `_association` applies them), with B02; code reading only, not profiled. GA-13's prototype was checked for
  mode 0 only.
- **Custom losses**: object route, no cache: GA-07, GA-08 (measured: 93% of the fit in `_evaluate_slow`).
- **NSGA-II** (`bgpy profiles/ga_profile.py diabetes 40 --nsga2`): same route, B02 active (48.7% hits). The
  per-generation front bookkeeping (`_pareto_front`, evolutionary_backends.py:328) is 0.6% of the fit. The cost is
  after the search: every front member and every incumbent is finalised (`_store_pareto_front`,
  evolutionary_fit.py:830): 24 finalisations, 31.5% of that short fit. Covered by GA-05.
- **Tuning phase**: the same route (above). **`predict` / `predict_proba`**: 22 ms and 21 ms for 5,577 rows
  (`bgpy profiles/ga_predict.py heloc 12`), one firing computation each, memberships of the used features only:
  not a bottleneck. **Pruning and finalisation**: GA-05, GA-06. **`evolutionary_search.py`**: GA-10.
  **`_growing_data.py`**: GA-20. **Mixture search** (`_MixtureSearchProblem`): object route plus one logistic
  regression per candidate, no cache (GA-07); not profiled.

### The open items of SPEED_UP_REVIEW.md

- **D02, compiled reductions.** The packaging objection recorded with D02 no longer holds as written: the library
  now ships an opt-in Cython extension with a pure-Python fallback (`ex_fuzzy/_ferl_kernels.pyx`, `setup.py`,
  `_ferl_backend.py`; BUILD-01 lists what is still missing for wheels), and an ahead-of-time kernel has no
  cold-start compilation, which is what made the Numba prototype slower on cold fits. What it would need now: a
  kernel that fuses the row products and the per-class sums of GA-13 in one pass over each rule's row, with
  explicit pairwise summation in both NumPy orders (selected by the probe `_streamed_fitness.Summation.measure`
  already runs), compiled without floating-point contraction or fast-math. It should come **after** GA-13 and
  GA-14 and a fresh profile: the Numba prototype's 1.16-1.20x was measured against the gather-and-product code
  that GA-13 replaces in plain NumPy, so the old number no longer says what a kernel would add. The evidence that
  remains for it is the large shape: at 40,000 rows the time is memory traffic over (rules x samples) temporaries,
  which only a fused loop removes.
- **C02 and Type-2 batching (C01 extended).** Not supported by the current evidence. Batching removes
  sample-independent overhead only (C01 won 0 of 16 at 3,200 samples), the benchmark's partitions are optimised so
  each candidate has its own memberships, and the tasks where speed limits the result are the large ones. The
  per-candidate overhead on small data is better removed by GA-01, GA-02, GA-03, GA-09 and GA-15, which also apply
  to Type-2.
- **C05, persistent workers.** Could not be measured (multi-process runs are forbidden in this audit). What it
  would need: the parent consults B02 first and dispatches only the fresh candidates (17-22 of 30 per generation
  early in a run, about 10 in steady state on small data), X shared read-only, results returned in population
  order. The first exact step is GA-07 (a) (cache lookups on the main thread), without which a runner recomputes
  the clones. It only matters if a benchmark unit may use more than one core.
- **D08, replacing pymoo.** Still not worth it: see above.

### Memory and complexity

- Scalar route, per candidate, transient: about 6 to 8 arrays of n x R x 8 bytes (the gathered block, the firing
  table, its transposed copy, the association table, the same again for the second pass). At n = 80,000, R = 30
  that is about 150 MB of traffic per candidate, none retained. The prototype of GA-13 allocates two full tables
  (firing and association) plus per-class temporaries.
- Retained: each incumbent keeps a private copy of X (GA-06): incumbents x n x d x 8 bytes.
- B02 keys: capacity x n_var x 8 bytes (about 40 MB at n_var = 19,800 for 256 entries); fine.
- Nothing quadratic in n. Quadratic in rules: `_population_fitness._decode_population` duplicate detection
  (GA-18), bounded by R = 30 in practice.

## ex_fuzzy/evolutionary_fit.py (2836 lines)

Checked: all six categories. Read in full; in detail `fit` (407-764), `_finalized_incumbents` (767-789),
`_finalized_rule_base` (792-827), `_store_pareto_front` (830), `_decode_membership_functions` (1726-1887),
`_decode_antecedents` (1984-2051), `_construct_ruleBase` (2054-2168), `_evaluate_slow` (2171-2191),
`_standard_population_objective`, `_can_batch_population`, `_evaluate_elementwise`, `_cached_population`,
`_score_fresh`, `_route_probe_state`, `_evaluate_gene_population` (2216-2453), `_activate_rows`, `_restore_rows`,
`_forget_row_state` (2547-2590), `_array_score` (2624-2680), `_gathers_conditions` (2689), `_evaluate` (2753-2776),
`_MixtureSearchProblem` (2802-2816), `predict`/`predict_proba`.
Hot paths: per fresh candidate `_array_score`: decode rules, decode the partitions (Python objects, per feature),
memberships of the used features (per feature x term, O(n) each), firing (O(n x R x A)), dominance twice
(O(n x R)). Per generation: one cache lookup per candidate, pymoo's operators, the callback. Per incumbent: one
full finalisation.

### GA-01: The partitions of every feature are decoded for each candidate, although only the used ones are read
- Where: evolutionary_fit.py:2002 `_decode_antecedents` calls `_decode_membership_functions` (1726-1887) for all
  features; driven from `_array_score`, evolutionary_fit.py:2661.
- Now: for each fresh candidate the decoder walks the partition genes of all d features and builds one `fs.FS` per
  term and one `fuzzyVariable` per feature: O(d x T) Python objects. The `used` mask is applied only afterwards (the
  normalised variables are built for the used features alone). A candidate reads at most R x A = 120 features;
  at d = 1700 it read 63 to 81.
- Change: give `_decode_membership_functions` the `used` mask. For an unused feature advance the gene pointer by
  `_partition_genes(self.n_lv_possible[f], fuzzy_type)` (evolutionary_fit.py:129, already computed at line 1749)
  and append `None`. Each variable is decoded from its own genes only (the running `next_fz0`/`fz3` are set at the
  feature's first term), so the used variables do not change. `_construct_ruleBase` (the final model) keeps
  decoding everything.
- Class: bit-identical. The used features get the same floats from the same genes; the unused ones are already
  `None` in the list `_decode_antecedents` returns and are never read on this route.
- Evidence: measured. `bgpy profiles/ga_profile.py synth:2000,1700,2 12`: `_decode_antecedents` is 66% of the
  search (39.96 of 60.2 s), of which `_decode_membership_functions` 34.7 s. `bgpy profiles/ga_wide.py
  synth:2000,1700,2 2`: with the unused features skipped, scores equal (==) on 54 of 54 candidates, 141.4 to
  56.5 ms per candidate, 2.50x (efficiency cores, provisional); together with GA-13, 20.3 ms, 6.98x, scores equal
  54 of 54. Type-1 only was run.
- Matters when: d much larger than 120. Benchmark GA on hiva_agnostic (d = 1617), Bioresponse (1776), kddcup09
  (212), APSFailure (170). Grid record: Bioresponse costs 0.24 s per generation with 2,000 rows, against 0.09 s for
  heloc with 5,577 rows and 23 features. This is why RULES-01 alone gains only 1.20x on hiva_agnostic.
- Effort / risk: S. The pointer must advance by exactly the width the chromosome reserves (the comment at
  1744-1747 records a past bug of that kind); categorical features already skip the same way.
- Verify: on recorded chromosomes of a wide fit, `_array_score` before and after must be equal (==) for every
  candidate (`ga_wide.py` does this); then the whole fit's `search_log` and final rule base must be equal for a
  fixed seed. Time the fit at d = 1700 and at d = 20 (must not regress). Repeat for Type-2.

### GA-02: No membership reuse between candidates under optimised partitions; a per-feature key makes it exact
- Where: evolutionary_fit.py:2661-2662 `_array_score` (`_decode_antecedents` then
  `rules._used_antecedents_memberships`, rules.py:491); the caches are installed in `_fitness._fitness_cache_scope`
  (`_fitness.py`:165-203).
- Now: every fresh candidate decodes and evaluates the memberships of all its used features: U x T trapezoids of
  O(n) each, with U about 20 used features at d = 23. B05 was rejected, but what B05 tested was reuse keyed on the
  antecedent indexes alone, which is wrong when the partitions differ. A feature's memberships depend only on that
  feature's column and its own partition genes (7 to 11 integers), and crossover and mutation leave most features'
  genes untouched from parent to child.
- Change: a fit-local LRU keyed on `(feature, bytes of that feature's partition genes)` holding the tuple of term
  membership arrays that `_used_antecedents_memberships` would return for it (and the decoded variable, so
  `_decode_antecedents` is skipped for hits too). Byte budget proportional to n (an entry is T x n x 8 bytes);
  cleared in `_forget_row_state` (evolutionary_fit.py:2576) like the firing cache; installed in
  `_fitness_cache_scope` under the same conditions as B02. Arrays stored read-only.
- Class: bit-identical. The cached arrays are the ones the same code would compute from the same genes and the
  same column; no arithmetic is reordered. Unconfirmed end to end: the hit rates are measured by replay, the
  cache itself was not implemented.
- Evidence: measured hit rates, by replaying the fresh candidates of real fits (`bgpy profiles/ga_proto.py heloc 70
  --no-timing`: 1,160 fresh candidates, 25,214 lookups, 87.2% / 90.1% / 90.3% hits at 8 / 64 / 256 MiB;
  `bgpy profiles/ga_proto.py credit-g 60`: 89.5%; `synth:748,4,2 150`: 82.1%; after 22 generations on heloc
  72.8-80.1%). Memberships are 22% of the search and partition decoding 9% on heloc and credit-g. Speed not
  measured.
- Matters when: optimised partitions (the benchmark GA, every task with numeric features); most at medium n where
  memberships are a fifth of the time. At 40,000 rows an entry is 0.96 MB, so the budget must grow with n; the
  replays at 30,000 and 40,000 rows cover only 4-5 generations (4-23% hits) and say nothing about a long run.
- Effort / risk: M. Memory is the risk: budget per fit, and release with the scope. Must be bypassed when rows
  change (growing data, streamed batches) and for Type-2 the key needs the Type-2 gene slice (same idea).
- Verify: fit with and without the cache, fixed seed: equal `search_log`, equal final rule base, equal scores of
  every candidate. Report hit rate and bytes held. Time heloc and a 40,000-row task.

### GA-03: No firing reuse under optimised partitions; a composite key extends B04 exactly
- Where: `_fitness.py`:116-158 `_FiringCache` and `_array_fitness.py`:198-220 `_cached_firing` (installed only for
  fixed partitions, `_fitness.py`:165-203); the uncached call is `_array_fitness.py`:147 `firing_strengths` from
  evolutionary_fit.py:2657-2680.
- Now: B04 caches a rule's firing column keyed on its antecedent indexes, valid only when the partitions are fixed.
  With optimised partitions every rule of every fresh candidate is fired again: firing is 37% of the search on heloc
  and 47% of `_array_score` at 40,000 rows.
- Change: key a rule's firing row on `(its condition features and term codes, the partition-gene bytes of exactly
  those features)`. Two candidates that share a rule and the partitions of its (at most 4) features share the row.
  Needs the rule-major layout of GA-13 so that a row is one contiguous array that can be stored and reused without
  a copy. Byte budget proportional to n (a row is n x 8 bytes). Only the features of the rules that miss need
  memberships (GA-02 serves those).
- Class: bit-identical. The row is a product of the same factors in the same order and the key determines every
  factor. Unconfirmed end to end: hit rates are measured by replay, the cache was not implemented.
- Evidence: measured hit rates by replay: heloc, 70 generations: 73.6% (8 MiB) and 77.1% (64 and 256 MiB) of 25,668
  rule lookups; credit-g, 60 generations: 90.7% of 25,041 at any budget; 748x4, 150 generations: 69.8% of 22,070.
  With both caches the numeric features whose memberships are evaluated fall from 25,214 to 2,457 on heloc (64 MiB)
  and from 4,172 to 437 on credit-g. Speed not measured.
- Matters when: optimised partitions, any n; the benchmark GA everywhere. The relative gain is largest where the
  firing dominates (n from 5,000 up), provided the budget holds enough rows (at n = 80,000 a row is 0.64 MB: 256 MiB
  holds 400 rows, about 13 candidates' worth, so measure before trusting the hit rate there).
- Effort / risk: M. Key construction must cost less than the row it saves on small n (one `tobytes` of 8 indexes plus
  up to 4 short gene slices per rule); measure on credit-g. Memory budget as in GA-02.
- Verify: as GA-02; in addition compare each reused row with a recomputed one (==) in a debug run.

### GA-04: Fit-constant work repeated per candidate in the membership step (clip, categorical terms, unread terms)
- Where: evolutionary_fit.py:2662 `_array_score` -> rules.py:491 `_used_antecedents_memberships` ->
  fuzzy_sets.py:1664-1684 `fuzzyVariable._term_memberships` (clip at 1679, stack at 1684);
  fuzzy_sets.py:305 `categoricalFS.membership`.
- Now, per candidate and per used feature: (a) the column `X[:, f]` (a strided view of a C-ordered X) is clipped to
  the variable's domain, which under optimised partitions is the fit-constant normalisation domain; (b) all T terms
  are evaluated and stacked into a new array although the rules read only some of them; (c) a categorical variable's
  crisp memberships (`np.equal(x, category).astype(float)`), which no gene changes, are recomputed.
- Change: once per problem (and again on a row change) keep, per numeric feature, the clipped column as a
  contiguous array, and per categorical feature its membership rows. Per candidate evaluate
  `fuzzy_set.membership(clipped_column)` only for the `(feature, term)` pairs that some rule reads.
- Class: bit-identical. The clip gives the same values once as each time; the trapezoid is elementwise; the terms
  not read never reach a product.
- Evidence: measured. heloc profile: `_clip` 1.41 s of the 24.84 s search (5.7%) over 60,799 calls. credit-g
  profile: `categoricalFS.membership` 1.32 s of 17.86 s (7.4%) over 145,555 calls. Included in the prototype of GA-13
  (scores equal on all candidates); not timed separately.
- Cross-reference: (a) is SETS-02 and (b) is RULES-02 (rules_sets audit, measured there together: heloc 1.87-2.00x
  with RULES-01). SETS-02 skips the clip and carries a signed-zero caveat; clipping once, as here, has none. New
  here: (c), the categorical memberships, and holding the clipped columns contiguous.
- Matters when: optimised partitions; categorical-heavy tasks for (c) (credit-g has 16 categorical features of 20;
  every whole-number column with at most 5 distinct values is categorical).
- Effort / risk: S. The clipped columns double the memory of X for the fit (n x d x 8), or less if built lazily per
  used feature. They must be rebuilt when rows change.
- Verify: scores equal (==) per candidate on recorded chromosomes, with categorical and numeric features.

### GA-05: Finalising an incumbent costs 4 to 12 candidate evaluations and is charged against the time budget
- Where: evolutionary_fit.py:792-827 `_finalized_rule_base`, called per incumbent by `_finalized_incumbents`
  (767-789) and per Pareto-front member by `_store_pareto_front` (830); lines 803, 805, 823.
- Now, per incumbent: (a) line 803 computes the memberships of **all d features**
  (`rules.compute_antecedents_memberships`) although the rule base reads at most 120; (b) the firing strengths are
  computed three times; (c) `add_rule_weights` runs three times and `add_classification_metrics` twice, with one
  scikit-learn `accuracy_score` call per rule (eval_rules.py:360). Benchmark accounting
  (benchmarks/equal_time.py:489-520) adds every earlier incumbent's finalisation time to an incumbent's finish
  time, so this cost moves late incumbents past the budget.
- Change: (1) pass `evaluation.X` at line 823 so the scoped firing is reused; (2) at line 803 compute memberships
  for the used features only (`rules._used_antecedents_memberships` with the rule base's used mask); (3) keep the
  pre-pruning firing table and take the surviving rules' columns after `purge_rules` instead of firing again
  (Type-1: a rule's column does not depend on the other rules); (4) the per-rule metrics belong to the evaluation
  audit.
- Class: bit-identical. (1) and (2) reuse or restrict the same computations. (3) is bit-identical for Type-1 if
  the selected columns are made contiguous as `score_candidate` does today (`_array_fitness.py`:268); unconfirmed
  here (EVAL-03 reports it checked).
- Evidence:
  - measured: one finalisation costs 72 ms against 6 ms per candidate on credit-g (12x), 155 ms against 35 ms on
    heloc (4.4x), 615 ms against 172 ms at 40,000x11 (3.6x), 2.5 s against 0.23 s at 2,000x1700 (11x); 9.8%,
    14.5% and 11.5% of the first three short fits; 31.5% of a short NSGA-II fit (24 finalisations).
  - measured: three firing computations per incumbent (`_firing_from_truth` 15 calls for 5 incumbents at
    40,000x11); `add_rule_weights` 15 calls 1.07 s, `fit_belief_weights` 0.95 s, `add_full_evaluation` 0.86 s,
    `add_classification_metrics` 0.64 s of 3.08 s. At d = 1700 the all-feature memberships are 1.2 s and
    `_construct_ruleBase` 0.8 s of each 2.5 s.
  - code reading: the cause of the third firing (the scope checks the identity of X, rules.py:2238; line 805
    stores `np.array(X)`, line 823 passes `np.asarray(X)`). EVAL-03 traced the same miss with
    `profiles/eval_finalize_firing_callers.py`.
  - grid record: finalisation 18.4 s for 173 incumbents on SDSS17, 19.2 s for 92 on airline, 8.4 s for 30 on
    APSFailure: about 3% of the 600 s.
- Cross-reference: EVAL-03 ((1) and (3)), EVAL-26 and RULES-04 ((2)), EVAL-01 and EVAL-02 ((c)). New here: the cost
  per incumbent in candidate evaluations, its multiplication by the anytime and NSGA-II paths, and the grid's share.
- Matters when: anytime runs with many incumbents (the benchmark GA: 30 to 226 incumbents per run), NSGA-II, wide
  data, large n.
- Effort / risk: S for (1) and (2), M for (3). The firing scope's identity check must keep protecting against a
  stale X.
- Verify: finalise the same incumbents before and after: equal rule bases (scores, weights, `proba_weights`) and
  equal evaluation metrics; count `_firing_from_truth` calls per incumbent (3 now, 2 after (1), 1 after (3)).

### GA-06: Every incumbent keeps a private copy of the training data
- Where: evolutionary_fit.py:805 `evr.evalRuleBase(rule_base, np.array(X), y, ...)`; `evalRuleBase.__init__`
  (eval_rules.py:39-58) keeps it as `self.X`; the evaluation object is stored with each incumbent
  (evolutionary_fit.py:767-789) and with each Pareto-front member (830).
- Now: `np.array(X)` copies X for every finalisation and the copy stays alive in the incumbent's evaluation.
  Memory grows as incumbents x n x d x 8 bytes and the copies are pickled with the classifier.
- Change: pass `np.asarray(X)` (no copy; the function does not write to X), or drop `evaluation.X` once the
  metrics are computed, as line 826 already does for `precomputed_truth`.
- Class: bit-identical. No value changes; only memory and the copy time.
- Evidence: measured. `bgpy profiles/ga_predict.py heloc 12`: 8 incumbents hold 8 distinct copies (7.8 MiB for a
  1.0 MiB X; none shares memory with the classifier's X); the pickled classifier is 9.1 MiB. Projection from the
  grid's incumbent counts (not measured): SDSS17 173 x 3.7 MB = 0.6 GB, airline 92 x 11.6 MB = 1.1 GB, APSFailure
  30 x 55 MB = 1.6 GB, Bioresponse 48 x 28 MB = 1.4 GB, per running unit.
- Cross-reference: EVAL-03 names the copy (code reading). New here: that it is retained per incumbent, the measured
  count and pickle size, and the projection.
- Matters when: anytime runs on wide or large tasks; several benchmark units in parallel on a 32 GB machine.
- Effort / risk: S. Check that no caller relies on the evaluation owning a private X (the firing scope compares
  identity, which GA-05 (1) uses).
- Verify: `np.shares_memory(incumbent evaluation X, classifier X)`; equal metrics; pickle size.

### GA-07: The genotype cache (B02) is bypassed by configurations where it would be exact
- Where: evolutionary_fit.py:620-623 `cache_enabled`; 637-679 (pymoo `checkpoints > 0` branch calls
  `optimize_with_checkpoints` outside `_fitness_cache_scope`, while the EvoX branch at 683 uses it);
  `_cached_population` 2330-2365.
- Now: (a) with a thread runner the cache is off (`self.thread_runner is None` is required), so each worker
  recomputes clones; (b) with pymoo and `checkpoints > 0` the built-in objective runs without B02; (c) custom
  losses and `_MixtureSearchProblem` (2802-2816) never consult it. Between 28% and 65% of the offspring are exact
  copies of already-scored genotypes (measured on the built-in route; the range is in the answers above), and
  these routes evaluate every one of them.
- Change: (a) do the lookups on the main thread in `_cached_population` and hand the runner only the misses; store
  results on the main thread after the map returns; (b) wrap the checkpoint branch in the same scope; (c) for a
  custom loss the cache is exact only if the loss is a pure function of the rule base and the data, so make it an
  opt-in flag (default off); the mixture objective is deterministic if its per-candidate logistic regression draws
  no random numbers (check its solver settings before enabling).
- Class: bit-identical for (a) and (b): same scores, fewer evaluations, and no random numbers are drawn in the
  evaluation. (c) bit-identical for pure losses only; behind a flag. Unconfirmed: none of the three was run.
- Evidence: measured for the custom loss: `bgpy profiles/ga_profile.py diabetes 25 --custom` shows 0 cache lookups
  and 1,103 ms per generation against about 45 ms for the built-in objective on the same data. (a) and (b): code
  reading only.
- Matters when: `runner > 1`, checkpointed fits, custom losses, mixture search. Not the benchmark GA.
- Effort / risk: S for (b), M for (a) (the runner interface receives a list of problems' rows), S for (c).
- Verify: equal `search_log` and final model with and without; count evaluations.

### GA-12: General Type-2 fits, and fits with non-numeric labels, never consult the genotype cache that is installed
- Where: evolutionary_fit.py:2753-2776 `_evaluate`: the cache lookup (2759-2764) sits inside the branch for Type-1
  and Type-2 with numeric labels; the `else` (2776) calls `_evaluate_slow` (2171-2191) directly.
- Now: `cache_enabled` (620-623) does not look at the fuzzy type or the labels, so the scope installs
  `_fitness_cache`, but a general Type-2 fit with the built-in objective takes the `else` branch: every clone is
  decoded into objects and scored again.
- Change: move the lookup and the `cache.put` above the branch, for the built-in objective (`standard_loss`) only.
- Class: bit-identical: the built-in objective is a pure function of the chromosome and the fit's data.
  Unconfirmed (code reading only).
- Evidence: code reading only. The clone rate on the routes that do use the cache is 28-65% (answers above).
- Matters when: general Type-2 fits, string labels. Not the benchmark.
- Effort / risk: S.
- Verify: equal `search_log` and final model; count `_evaluate_slow` calls.

### GA-08: Custom-loss route: object decoding, rule weights and firing recomputed about five times per candidate
- Where: evolutionary_fit.py:2171-2191 `_evaluate_slow`.
- Now: every candidate (clones included) builds the object rule base (`_construct_ruleBase`), computes the rule
  weights through `evalRuleBase.add_rule_weights()` and then calls the loss, which fires the rule base again for its
  own prediction. 3,930 firing computations for 750 evaluations.
- Change: run the body of `_evaluate_slow` inside `rule_base._firing_cache_scope()` (rules.py:2147), the scope
  finalisation already uses, so the weights and the loss's prediction share one firing table (both receive
  `self.X`, the same object); and GA-07 (c).
- Class: bit-identical: the scope returns the table the same call would compute, for the same X object.
  Unconfirmed (not prototyped): a loss that passes a different X object makes the scope miss, and then nothing
  changes.
- Evidence: measured. `bgpy profiles/ga_profile.py diabetes 25 --custom`: `_evaluate_slow` is 93% of the fit;
  `add_rule_weights` 26.6%, `_construct_ruleBase` 11.4%, the loss (scikit-learn `matthews_corrcoef` plus
  `winning_rule_predict`) 55%.
- Cross-reference: EVAL-04 describes the same repeated evaluation from the evaluator's side.
- Matters when: custom losses only. Not the benchmark.
- Effort / risk: S. The scope must be released per candidate (it is a context manager).
- Verify: equal losses per candidate with and without the scope; count `compute_firing_strengths` calls.

### GA-09: Each decoded term is built twice as a Python object (raw, then normalised)
- Where: evolutionary_fit.py:2002-2051 `_decode_antecedents` (raw variables from `_decode_membership_functions`,
  then a second `fs.FS` and `fuzzyVariable` per used feature with the parameters mapped to the data domain).
- Now: about 2 x T x U object constructions and as many small `np.array` calls per candidate, only to call
  `membership` once per term.
- Change: on the array route compute the normalised trapezoid parameters of a used feature as one small array with
  the same expressions, and call `fs.trapezoidal_membership` on the clipped column (GA-04) directly, with no `FS`
  or `fuzzyVariable` objects. With GA-02 this runs only for cache misses.
- Class: bit-identical if the parameter arithmetic keeps the order of lines 2006-2051. Unconfirmed (not
  prototyped; the prototype of GA-13 keeps the objects).
- Evidence: measured share: `_decode_antecedents` 9.5% of the search on credit-g, 9.0% on heloc, 11% in the Type-2
  profile at 409x8, 0.7% at 40,000 rows.
- Matters when: small and medium n, optimised partitions.
- Effort / risk: M. Type-2 needs its own parameter layout; the final model must keep building objects.
- Verify: memberships equal (==) to the object path for random genes, Type-1 and Type-2; then per-candidate scores.

Nothing found:
- Parallel: the thread runner and worker initialiser are as C04 and C05 describe; nothing new beyond GA-07 (a).
- Numerics-changing: no numerics-only shortcut is worth proposing here; the exact items above come first.
- Compiled: see D02 in the answers above.
- Startup: `import ex_fuzzy.evolutionary_fit` costs 3.94 s on the efficiency cores
  (`profiles/importtime_evolutionary_fit.txt`, another auditor's log), of which scikit-learn 2.73 s and pandas
  1.01 s; this module's own code 14 ms, `_problem`, `_proba`, `_fitness`, `evolutionary_search` under 4 ms each.
  `StratifiedKFold` (line 39) could be imported lazily, but `sklearn.base` is needed for the class definition and
  `sklearn.metrics` by `eval_rules`, so nothing would be saved; see EVAL-24, EVAL-25, SETS-04, UTILS-01.
- `predict` / `predict_proba`: not a bottleneck (answers above).

## ex_fuzzy/_array_fitness.py (283 lines)

Checked: exact algorithmic, exact caching, compiled, numerics. Read in full: `decode_rule_arrays` (41-98),
`_decode_condition_rows` (101-144), `firing_strengths` (147-195), `_cached_firing` (198-220), `score_candidate`
(223-283).
Hot paths: per fresh candidate one `decode_rule_arrays`, one `firing_strengths` (O(n x R x A)), two `_dominance`
passes and two association tables (O(n x R) each), two `argmax` and two `max` over (n, R).

### GA-13: Score the candidate on a rule-major table built by left-to-right products of membership rows
- Where: `_array_fitness.py`:147 `firing_strengths` -> rules.py:371-438 `_gather_firing_from_conditions` (block copy
  at 421-428, `np.prod(np.take(...), axis=2)` at 436); `_array_fitness.py`:251-256 and 268-277 `score_candidate`;
  `_fitness.py`:254 and 275 `_dominance`.
- Now, per candidate: the used terms are copied into a `(rows, terms + 1)` block table, 4 MiB at a time;
  `np.take` gathers a `(rows, rules, A)` array and `np.prod` reduces its 4-wide last axis; the result is written
  into a sample-major `(n, R)` table; `_dominance` then copies it transposed (`np.ascontiguousarray(firing.T)`) and
  copies each class's columns twice (`table[rows][:, match]` then `ascontiguousarray`); the association table is
  built sample-major; `argmax` and a separate `max` each scan it.
- Change: build the firing table rule-major, one contiguous row per rule: copy the first condition's membership row
  and multiply by the next ones in increasing feature order (`np.multiply(row, values, out=row)`). Run
  `_dominance`'s reductions on that table as they are (it is the `table` of line 254 without the copy); take each
  class's columns with `np.take(block, class_index, axis=1)` (one copy, contiguous) using class indexes computed
  once per fit; build the association rule-major, `winners = argmax(axis=0)`, and read the winner's value with
  `association[winners, arange(n)]` instead of a second `max`, as `_torch_fitness.py`:442 already does.
- Class: bit-identical. Products of the same factors in the same order (the padding ones multiply exactly); every
  sum runs over the same contiguous rows with the same pairwise order as today; `argmax` returns the first maximum
  along the rule axis in both layouts; the gathered value is the maximum itself. Rules without conditions never
  reach the table: the decoder drops them (`_array_fitness.py`:128, `active`).
- Evidence: measured, with GA-04, GA-14 and GA-16 included (the prototype `Proto.score` in
  `profiles/ga_proto.py`; scores compared with == against `FitRuleBase._array_score` on the fresh candidates of
  real fits; NumPy 2.5.5; Type-1, `ds_mode` 0, optimised partitions):

  | command (`bgpy profiles/ga_proto.py ...`) | shape, route | scores equal | ms per candidate | ratio |
  |---|---|---|---|---|
  | `credit-g 60` | 533x20, condition rows | 1,045 of 1,045 | 8.21 -> 2.78 | 2.95x |
  | `heloc 22` | 5577x23, condition rows | 362 of 362 | 52.16 -> 14.00 | 3.73x |
  | `synth:40000,11,3 4` | 40000x11, condition rows | 70 of 70 | 235.63 -> 68.86 | 3.42x |
  | `synth:30000,5,2 5` | 30000x5, dense gather | 90 of 90 | 107.10 -> 29.07 | 3.68x |
  | `synth:748,4,2 150` | 748x4, dense gather | 1,170 of 1,170 | 3.56 -> 4.13 | **0.86x (slower)** |
  | `ga_wide.py synth:2000,1700,2 2` (with GA-01) | 2000x1700 | 54 of 54 | 141.4 -> 20.3 | 6.98x |

  All ratios are efficiency cores, provisional (the two timing repeats differ by up to 1.8x on the shared cores;
  the minimum is reported), and are for one fresh-candidate evaluation, which is 87-97% of the search. The split
  between GA-13, GA-04, GA-14 and GA-16 was not timed.
- Cross-reference: the firing kernel is RULES-01 (rules_sets audit), which keeps the sample-major `(n, R)` output
  and measured 1.43-1.77x on whole seeded fits for the kernel alone and 1.87-2.05x with lazy terms. New here: the
  table stays rule-major through dominance, association and winners, which removes the transposed copy and the
  second pass; the equality check covers the whole objective.
- Matters when: the benchmark GA on every task with d > 6 (35 of 38 tasks), most at n from 5,000 up (firing plus
  dominance are 49-68% of the candidate there). On the dense route (d <= 6) it wins at 30,000 rows and loses at
  748 rows, where the per-rule Python loop costs more than the packed gather: keep the current code below a
  size threshold, or measure the crossover before switching that route.
- Effort / risk: M. The firing kernel lives in rules.py and is shared with prediction and other callers; add the
  rule-major kernel beside it instead of changing its output layout. The firing cache (B04) and the packed table
  (fixed partitions) assume sample-major columns. Not verified here: Type-2, `ds_mode` 1 and 2, fixed partitions,
  `allow_unknown=True`, NumPy up to 2.2 (the reductions are unchanged, but check both summation orders).
- Verify: `ga_proto.py` on recorded chromosomes (== on every score) for each of the unverified configurations;
  then whole fits with a fixed seed: equal `search_log`. Time credit-g, heloc, a 40,000-row task and a d <= 6 task.

### GA-14: The second dominance and association pass after pruning recomputes what the first pass holds (Type-1)
- Where: `_array_fitness.py`:268-272 `score_candidate`; the same pattern at `_fitness.py`:487-493 `score_rulebase`,
  `_population_fitness.py`:226-229 `score_population`, `_torch_fitness.py`:457 `_score_chunk`.
- Now: after pruning, the surviving columns are copied (`np.ascontiguousarray(firing[:, keep])`) and `_dominance`
  and `_association` run again on them, even when no rule was pruned. For Type-1 every reduction of `_dominance`
  is per rule, so the survivors' scores are the first pass's scores, bit for bit. `_streamed_fitness.py`:308-331
  (`_DominanceSums.scores(keep)`) already relies on exactly this, and skips its third pass when `keep.all()` (402).
- Change: Type-1: `scores = scores[keep]`, association rows of the survivors kept; if `keep.all()` reuse the first
  pass's winners and their values, otherwise one `argmax` over the kept rows. Type-2: keep the second pass only
  when exactly one rule survives (the layout of the per-rule denominator changes then, as the streamed route
  documents); otherwise reuse.
- Class: bit-identical for Type-1 on the scalar route (verified inside the prototype of GA-13: 2,791 candidates).
  Unconfirmed for Type-2 and for the object, batched and device routes, by the argument the streamed route ships.
- Evidence: measured as part of GA-13. `_dominance` (two passes) is 12% of the search on heloc and 21% of
  `_array_score` at 40,000 rows; the second association, `argmax` and `max` are on top.
- Matters when: every route and every task; the benchmark GA.
- Effort / risk: S. NaN scores are kept by the pruning rule and must stay kept; `ds_mode` 2 uses the weights of
  the survivors.
- Verify: per-candidate scores equal (==) to the two-pass code, including candidates where rules are pruned,
  where none is, and where one survives (Type-2).

### GA-15: `_decode_condition_rows` overhead on small data
- Where: `_array_fitness.py`:101-144 `_decode_condition_rows` (two argsorts, five `take_along_axis`, a per-class
  loop).
- Now: fixed overhead per candidate, independent of n: `decode_rule_arrays` is 11% of the search on credit-g
  (1.94 s of 17.86 s, `take_along_axis` 12,860 calls 0.50 s), 2.2% on heloc.
- Change: gather the features and codes with one fancy index built from a single `arange` in place of the five
  `take_along_axis` calls (same `order` and `packing` permutations), and group by consequent with one stable
  argsort instead of the per-class loop.
- Class: bit-identical if the resulting row order and the order of conditions within a row are the same (stable
  sorts on the same keys). Unconfirmed (not prototyped).
- Evidence: measured share only (credit-g and heloc profiles).
- Matters when: small n (the tasks whose last incumbent already comes early), so low priority.
- Effort / risk: S. Duplicate features within a rule and the first-occurrence rule for duplicate rules must be
  preserved.
- Verify: decoded arrays equal for random chromosomes with duplicate and missing conditions.

Nothing found:
- Parallel: nothing in this file runs in parallel; one candidate is too small to split.
- Compiled: see D02 in the answers above; no finding beyond it.
- Startup: imported lazily inside the first fit (HARN-08); no cost of note.

## ex_fuzzy/_fitness.py (533 lines)

Checked: exact algorithmic, exact caching, numerics, compiled. Read in full: `_FitnessCache` (54-93),
`_ClassMaskCache` (96-113), `_FiringCache` (116-158), `_fitness_cache_scope` (165-203), `_dominance` (231-280),
`_consequent_runs`, `_association` (293-302), `score_rulebase` (441-500), `score_rulebase_objects` (503-533).
Hot paths: `_dominance` per candidate, twice: O(n x R) with three full copies of the firing table per pass.

### GA-16: `_dominance` copies the firing table three times per pass; class masks are rebuilt per candidate
- Where: `_fitness.py`:254 (`np.ascontiguousarray(firing.T)`), 275 (`np.ascontiguousarray(table[rows][:, match])`:
  a slice, a boolean-indexed copy, then a contiguity pass), 96-113 `_ClassMaskCache` created per candidate at
  `_array_fitness.py`:252.
- Now: every caller hands a sample-major table, so the transposed copy is needed; the boolean index scans the
  mask per run; the masks `y == k` are fit constants but are recomputed for each candidate (K comparisons of n).
- Change: accept a rule-major contiguous table (GA-13 supplies one) and skip the copy when the input is already in
  that layout; replace the boolean index by `np.take(table[rows], class_index[k], axis=1)` with `class_index`
  built once per fit and kept with the label domain; keep the masks with it too.
- Class: bit-identical: the gathered columns are the same values in the same order in a contiguous array, so each
  row's pairwise sum is unchanged. Verified as part of GA-13's prototype; this is the `_fitness.py` half of that
  package, not a separate gain.
- Evidence: measured: `_dominance` self time 1.51 s of 2.89 s on heloc and 2.35 s of 4.75 s at 40,000 rows, with
  `ascontiguousarray` 2.15 s there. Included in GA-13's measurement.
- Matters when: every route that calls `_dominance` (scalar, object, streamed fallbacks); the benchmark GA.
- Effort / risk: S. `mask_cache` is optional in the signature; callers without labels must keep working.
- Verify: `_dominance` output equal (==) for both layouts on random tables, Type-1 and Type-2, both NumPy
  summation orders.

### GA-11: The Type-2 denominator's per-rule strided sums have an exact vectorised form
- Where: `_fitness.py`:250-252 `_dominance` (`np.fromiter((np.sum(firing[:, index]) for index in range(n_rules)))`).
  The docstring (lines 236-240) and SPEED_UP.md say no vectorised form reproduced this summation order.
- Now: one Python-level `np.sum` per rule over a strided `(n, 2)` view of the `(n, R, 2)` table: memory is read
  with a stride of R x 16 bytes, R times per pass, two passes per candidate.
- Change: the order of that sum is the one `_streamed_fitness` already documents and probes for a strided layout:
  the 2n values (lower and upper interleaved) are cut into buffers of `np.getbufsize()` values, each buffer is
  summed as a pairwise tree, and the buffer sums are added left to right from 0. Computed for all rules at once
  on a rule-major contiguous `(R, 2n)` table: `total = zeros(R); for start in range(0, 2n, bufsize): total = total
  + np.sum(flat[:, start:start + bufsize], axis=1)`. With one rule the view is contiguous and the sum is a single
  tree (`np.sum(flat, axis=1)`). Select the form with the `Summation.measure` probe and keep the per-rule sums
  when the probe matches neither known order.
- Class: bit-identical on the running NumPy (2.5.5): equal (==) on 300 of 300 random tables, n from 1 to 100,003,
  1 to 30 rules, uniform, sparse and wide-range values. Version-dependent by nature (which layouts NumPy buffers
  changed in 2.3), hence the probe. Not checked on NumPy up to 2.2.
- Evidence: measured. `bgpy profiles/ga_t2_denominator2.py`: per pass at 30 rules, per-rule sums against the
  buffered form on a rule-major table: 0.277 -> 0.021 ms at n = 409, 11.0 -> 0.19 ms at 5,577, 231 -> 1.5 ms at
  40,000 (efficiency cores, provisional). From today's sample-major table the transposed copy it needs costs as
  much as it saves (12.2 ms and 241 ms), so it pays only with a rule-major Type-2 table (GA-13 extended to
  Type-2). Share: the per-rule sums are 4.4% of the Type-2 fit at 409x8 (`ga_profile.py diabetes 40 --t2`); the
  whole Type-2 `_dominance` is 11.1% of the fit at 5,577 rows (`ga_profile.py heloc 8 --t2`). Four other forms
  tried in `profiles/ga_t2_denominator.py` are not equal (64 to 185 of 240 tables).
- Matters when: Type-2 fits, growing with n. Not the benchmark (Type-1).
- Effort / risk: S once the Type-2 table is rule-major; otherwise not worth it. The buffer size is
  `np.getbufsize()`, which a user can change: read it, do not hard-code 8192.
- Verify: `_dominance` equal (==) to the current code on random Type-2 tables for 1, 2 and many rules, on NumPy
  2.2 and 2.3+; then per-candidate scores of a Type-2 fit.

Nothing found:
- Exact caching: `_FitnessCache` keys on the chromosome bytes; hashing 530 to 19,000 integers per lookup is
  negligible in the profiles.
- Parallel, startup: nothing.

## ex_fuzzy/_population_fitness.py (348 lines)

Checked: exact algorithmic, complexity, exact caching. Read in full: `chunk_size` (21-34), `_decode_population`
(46-87), `_firing_population` (90-129), `_dominance_population` (132-151), `score_population` (176-239),
`_RouteProbe` (242-348).
Hot paths: fixed-partition Type-1 fits only (not the benchmark): per chunk of candidates one gather and two
dominance passes.

### GA-18: Duplicate-rule detection in `_decode_population` is quadratic in the rules
- Where: `_population_fitness.py`:75-80 `_decode_population`.
- Now: for each candidate, each rule is compared with every earlier rule: O(P x R^2 x d) comparisons in a Python
  loop.
- Change: per candidate, find first occurrences with a dictionary on `row.tobytes()` (as the scalar decoder does,
  `_array_fitness.py`:77-88), keeping the first occurrence's position.
- Class: bit-identical if the kept rule is the first occurrence and the order of the kept rules is unchanged.
  Unconfirmed (not prototyped).
- Evidence: code reading only. With R = 30 it is bounded (435 comparisons of length d per candidate).
- Matters when: batched route with many rules (R of 100 or more). Not the benchmark.
- Effort / risk: S.
- Verify: decoded populations equal for random chromosomes with planted duplicates.

Nothing found:
- The second `_dominance_population` at line 226 is the batched instance of GA-14.
- `_RouteProbe`: times both routes on real generations and reads the dispatch profile once; its cost is two
  generations per fit. During a growing-data ramp it is reset every generation (GA-20).
- Compiled, parallel, startup, numerics: nothing specific.

## ex_fuzzy/_streamed_fitness.py (417 lines)

Checked: exact algorithmic, exact caching, numerics, memory. Read in full, in detail `_SumLayout`,
`Summation.measure`, `_DominanceSums` (to 331) and the three-pass driver (to 417).
Hot paths: per candidate up to three passes over the data in batches; the firing of a batch is recomputed in each
pass (bounded memory is the purpose of the route).

Nothing found:
- Exact algorithmic: the route already has what GA-14 proposes for the others (survivors keep their sums; third
  pass skipped when nothing is pruned), and its documented summation orders are what GA-11 uses.
- Exact caching: firing per batch could be kept between passes only by giving up the memory bound; not proposed.
- `Summation.measure` runs once per problem and again after each row change (`_forget_row_state`); negligible.
- Parallel, compiled, startup: nothing. Not used by the benchmark (no `batch_size`).

## ex_fuzzy/_torch_fitness.py (652 lines)

Checked: exact algorithmic, numerics (code reading only; no CUDA here and the benchmark uses pymoo). Read in full,
in detail `TorchObjective.build` (to 278) and `_score_chunk` (382-465).
Hot paths: per chunk of candidates, slot-by-slot products on the device, one dominance, pruning, a second
dominance.

Nothing found beyond GA-14 (the second `_dominance` at line 457 is its device instance). This route already clips
the columns once (275-278), multiplies conditions left to right (423-431) and gathers the winner's value (442):
it is the model for GA-04 and GA-13. Caching, parallel, compiled, startup: not assessed (cannot run here).

## ex_fuzzy/evolutionary_backends.py (782 lines)

Checked: exact algorithmic, startup, parallel, method change. Read in full: `_ParetoProgress` (80-124), the
algorithm builders (140-200), `_run_ga_loop` (204-325), `_pareto_front` (328), `optimize` (343-396),
`optimize_with_checkpoints` (398-456), the EvoX backend (459-700), `release_problem_data` (703-723).
Hot paths: per generation `algorithm.next()` (pymoo mating, evaluation, survival), then `pop.get('F')`, a lexsort,
`pop.get('X')[best]`, the callback and the deadline check.

### GA-19: Between a quarter and two thirds of each generation's offspring are exact copies of scored genotypes
- Where: evolutionary_backends.py:145-170 (the GA is built with `eliminate_duplicates=False`) and `_run_ga_loop`
  (204-325).
- Now: 28% of the offspring in the first 12 generations at d = 1700, 43-49% over the first 40-150 generations on
  four shapes, and about 65% in steady state on diabetes (409x8) are genotypes already in the B02 cache. A
  generation then explores 10 to 22 new candidates of 30, and pymoo's operators run for all 30.
- Change (method change, for the record, not a recommendation to apply blindly): eliminate duplicates against the
  current population, or keep generating offspring until 30 unseen genotypes exist. Either changes the random
  stream and the search trajectory. SPEED_UP.md's note under B03 already records why duplicate elimination was not
  turned on.
- Class: method change. The search visits different candidates.
- Evidence: measured: cache hit rates in `ga_generations.py diabetes 70 --window 100` (steady state) and in the
  `ga_profile.py` runs listed in the answers.
- Matters when: the equal-time benchmark, where the budget is time and not evaluations. The high rates are on
  small tasks late in the run, which have usually stopped improving; on the large tasks, which reach 42-919
  generations, the rate is nearer the lower end.
- Effort / risk: S to try, but it needs the benchmark's validation protocol to judge, not a timing.
- Verify: not an identity; compare validation results at equal time on the pilot tasks.

Nothing found:
- Exact: `_run_ga_loop`'s own per-generation work is negligible in every profile (self time 0.002 s of 26.8 s at
  40,000 rows); pymoo's share is in the answers above.
- Checkpoints: `optimize_with_checkpoints` runs outside the cache scope on pymoo (GA-07 (b)).
- NSGA-II bookkeeping: `_pareto_front` per generation 0.6% of a short fit; `_ParetoProgress.improved` runs only
  with patience and works on the front (at most P points).
- EvoX backend: code reading only; nothing found. Compiled: nothing.

## ex_fuzzy/_problem.py (300 lines)

Checked: startup, exact algorithmic. Read in full.
Hot paths: none per candidate; pymoo's classes are imported lazily when the problem is built.

### GA-17: pymoo's import and set-up are charged to the first fit's time budget (cross-reference to HARN-08)
- Where: `_problem.py`:234-235 (lazy import of pymoo's `Problem`), evolutionary_backends.py:145-150 (the
  algorithm's imports).
- Now: the benchmark's clock starts before `fit`, and pymoo is first imported inside it. HARN-08 measured it in
  the state the harness leaves the process in: about 115 modules, 0.75 s of import inside the genetic learner's
  first fit (efficiency cores, provisional). Here: the first generation's non-evaluation time is 149 ms against
  5 ms for a steady generation in a process where part of pymoo was already loaded.
- Change: none needed in the library; the lazy import is right for users who never fit. HARN-08 proposes a
  discarded warm-up fit before the clock.
- Class: method change, as HARN-08 classifies it (it moves one-off work off the clock; no model changes).
- Evidence: measured: `bgpy profiles/ga_generations.py diabetes 70 --window 100`, first generation "other" 148.7 ms;
  HARN-08 for the import itself.
- Matters when: never materially: under 1 s of 600 s, once per process.
- Effort / risk: S; a protocol decision.
- Verify: as HARN-08.

Nothing found: the problem wrapper adds no per-candidate work (`_evaluate_elementwise` self time 0.000 s).

## ex_fuzzy/_dispatch_profile.py (131 lines)

Checked: startup, exact caching. Read in full.
Hot paths: none. `decision_for` reads and parses the JSON profile once per fit, when the route probe is created.

Nothing found: audited, nothing found. The benchmark's configuration never reaches the probe (no batched route).

## ex_fuzzy/evolutionary_search.py (228 lines)

Checked: exact algorithmic, exact caching. Read in full: `ExploreRuleBases.__init__` (to 112),
`_construct_ruleBase` (143-179), `_evaluate` (182-199).
Hot paths: per candidate an object rule base built from a fixed pool of candidate rules, then the object scorer
(`_fitness.score_rulebase`), which fires every rule again.

### GA-10: `ExploreRuleBases` rebuilds fit-constant structures and firing columns for every candidate
- Where: evolutionary_search.py:160-161 `_construct_ruleBase` (`self.candidate_rules.get_rules()` and
  `sum([[ix] * len(rule_base) ...], [])` per candidate), 182-199 `_evaluate`.
- Now: the candidate pool and its partitions are fixed for the whole search, so the firing column of every pool
  rule is a fit constant; yet each candidate recomputes the rule list, the consequent list (quadratic list
  concatenation), builds `RuleBaseT1` objects and fires its selected rules from the memberships. It gets none of
  B02, B04 or the array evaluator.
- Change: in `__init__` compute once the pool's rule list, consequents and the `(n, pool)` firing table; per
  candidate select columns, make them contiguous and call the array scorer (`_array_fitness.score_candidate` with a
  decoded candidate, or `_fitness.score_rulebase` given the firing). Install the genotype cache for this problem.
- Class: bit-identical if the selected columns are made contiguous in the candidate's rule order before
  `_dominance` (it does that itself today). Unconfirmed (not prototyped, not profiled).
- Evidence: code reading only.
- Matters when: `RuleMineClassifier` (classifiers.py:128) and `RuleFineTuneClassifier` (classifiers.py:740). Not
  the benchmark's `FuzzyRulesClassifier` path.
- Effort / risk: M. Memory n x pool x 8 bytes for the table (bound the pool or chunk it).
- Verify: per-candidate objective equal (==) to the object path for random selections.

Nothing found: parallel, compiled, startup, numerics: nothing specific to this file.

## ex_fuzzy/_growing_data.py (103 lines)

Checked: exact algorithmic, method change, exact caching. Read in full: `GrowingData` (ramp at 54, `advance`
86-103).
Hot paths: per generation of the ramp, one `_activate_rows(np.sort(self.order[:size]))`.

### GA-20: The growing-data schedule is tied to `n_gen`, so it cannot be used by an anytime run
- Where: `_growing_data.py`:54 (`ramp = min(n_gen - 1, round(full_data_at * n_gen))`) and 86-103 `advance`;
  evolutionary_fit.py:2547-2590 (`_activate_rows`, `_forget_row_state`).
- Now: the subset grows over a fraction of `n_gen`. The benchmark's anytime run passes `n_gen = 10**9`, so a ramp
  would never finish; the option is unusable exactly where the large tasks need it (grid record: 42 to 919
  generations in 600 s on the tasks with 38,000 rows or more). In addition, every generation of the ramp clears
  the firing cache, drops the packed table and resets the route probe, so the batched route never runs during a
  ramp.
- Change: a schedule in elapsed time (fraction of `time_limit`) or in evaluations when `time_limit` is set; and
  grow in a few steps instead of every generation so the fit-local state survives between steps.
- Class: method change. Candidates are scored on different rows, so the search differs; SPEED_UP.md's C03 section
  lists a growing subset as the proposed next step, and this is the constraint it would hit.
- Evidence: code reading (schedule) and grid record (generations reached). Not run.
- Matters when: the benchmark GA on tasks with tens of thousands of rows.
- Effort / risk: M. A time-based schedule makes the run depend on machine speed (already true of `time_limit`).
- Verify: not an identity; validation results at equal time on the large pilot tasks.

Nothing found: exact items: the row activation itself is a sort of indexes and a fancy-indexed copy per step; cheap.
Compiled, parallel, startup: nothing.

## Not done

- The split of GA-13's measured ratio between its parts (GA-04, GA-13, GA-14, GA-16).
- Profiles of mixture search, general Type-2 and `ds_mode` 1 and 2 (code reading only).
- Anything multi-process (C05) or on CUDA (D04, `_torch_fitness`): not allowed or not available here.
- GA-02 and GA-03 as working caches: only their hit rates were measured.

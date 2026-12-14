# regression

Files: `ex_fuzzy/evolutionary_fit_regression.py`, `ex_fuzzy/rule_mixture.py`, `ex_fuzzy/centroid.py`,
`ex_fuzzy/cognitive_maps.py`, all read in full. Supporting code read as far as the findings need it:
`_problem.py`, `evolutionary_backends.py` (both backends), `_fitness.py` (caches, `score_rulebase`),
`_array_fitness.py`, `_population_fitness.py`, `_streamed_fitness.py` (`_SumLayout`, `_StreamingSum`),
`rules.py` (`_gather_firing_from_arrays`, `_ConditionRows`, the centroid call sites), `evolutionary_fit.py`
(`_cached_population`, `_MixtureSearchProblem`, the mixture call sites).

Evidence rules used below. Every measurement ran through `bgpy -B` (efficiency cores, one thread); scripts and
their outputs are in `speedup/profiles/regression_*`. Seconds are meaningless; shares are usable; every ratio
is labelled "efficiency cores, provisional". None of these files is exercised by the grid
(`lite_timings.txt` holds classification learners only, and `benchmark_tabarena.py` builds no regressor and no
mixture), so no finding here has a grid record: evidence is "measured" or "code reading only".

Status of this file: complete. 29 findings (REG-01 to REG-29). By class: 20 bit-identical (REG-01 to 06, 08 to
15, 17, 20, 22, 25, 27, 29; of these REG-10, 11(c), 15 and 22 are not confirmed by a test and say so), 4
rounding-only (REG-07, 21, 24, 28), 4 method change (REG-18, 19, 23, 26) and one list of numerics-changing
options (REG-16, rounding-only and method change). Two findings record defects met on the way, not speedups:
REG-18 (wrong memo hits in `mixture_search` with optimised partitions) and REG-23 (a centroid loop that does not
terminate). Nothing in the repository was changed.

## ex_fuzzy/evolutionary_fit_regression.py (1470 lines)

Checked: all six categories. Read in full: every function and class of the file (validators, `_apply_rule_mode`,
`_slot_conditions`, `_repeated_rows`, the three rule-base classes, `_mamdani_defuzzify`, `FitRuleBaseRegression`
with its NumPy and PyTorch objectives and `_construct_ruleBase`, `BaseFuzzyRulesRegressor`).

Hot paths: pymoo hands `FitRuleBaseRegression._evaluate` (819) a whole population; it loops over the candidates
in Python (824-827). Per candidate, `_fast_predict` (774) rounds the genes, decodes them into at most `nAnts`
conditions per rule (`_rule_conditions`, 692) or a rules x features term matrix (`_rule_term_matrix`, 662),
gathers the memberships from the precomputed `(samples, features, terms + 1)` tensor and multiplies them
(`_condition_firing`, 720, or the dense gather at 784-785), applies the rule mode, then either a row sum, a
`firing[covered] @ consequents` product, a division and a clip (crisp, 800-810) or `_mamdani_defuzzify` (462).
`_fitness` (812) is one residual sum. Nothing is solved: there is no least-squares step, the consequents are
genes. The final model is one `_construct_ruleBase` call (1152); `predict` walks the rules in Python (254-281).

Measured stage shares of a seeded fit (`bgpy -B profiles/regression_stage_profile.py <label> <n> <d> <gens> <pop>
[consequent] [mode] [unique]`, outputs `profiles/regression_stage_*.txt`; a timed copy of `_fast_predict`,
checked bit for bit against the library on 20 chromosomes before each fit; 30 rules, 4 antecedents, 3 terms,
population 50):

| Share of `_evaluate` | crisp additive 1000x8 | crisp additive 10000x8 | crisp additive 200x8 (dense route) | crisp sufficient 1000x8 | crisp additive unique 1000x8 | fuzzy additive 1000x8 | fuzzy additive 10000x8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decode genes into conditions / term matrix | 24.1% | 3.4% | 24.9% | 19.7% | 22.1% | 7.8% | 0.8% |
| active mask (and repeats with `unique_antecedents`) | 0.7% | 0.1% | 4.1% | 0.5% | 12.7% | 0.2% | 0.0% |
| firing: gather + product | 43.2% | 65.3% | 34.2% | 34.9% | 37.2% | 13.4% | 19.3% |
| rule mode (`_apply_rule_mode`) | 0.1% | 0.0% | 0.5% | 20.1% | 0.1% | 0.1% | 0.0% |
| row sum of firing | 3.8% | 2.9% | 3.5% | 3.3% | 3.4% | - | - |
| `firing[covered]` copy | 9.4% | 14.9% | 6.6% | 6.9% | 8.8% | - | - |
| matmul with the consequents | 2.6% | 2.4% | 2.4% | 1.8% | 2.8% | - | - |
| clip | 4.2% | 1.9% | 6.5% | 3.7% | 3.2% | - | - |
| Mamdani: firing per output set | - | - | - | - | - | 5.8% | 8.0% |
| Mamdani: min/max over samples x sets x universe | - | - | - | - | - | 49.8% | 45.6% |
| Mamdani: mass and centroid | - | - | - | - | - | 14.5% | 17.2% |
| decode output curves | - | - | - | - | - | 3.9% | 0.6% |
| residual sum (`_fitness`) | 1.7% | 0.8% | 3.0% | 1.4% | 1.8% | 0.9% | 0.8% |
| `_evaluate` as a share of the whole fit | 85.3% | 97.4% | 73.3% | 87.4% | 87.6% | 95.9% | 99.0% |
| optimizer and everything outside `_evaluate` | 14.7% | 2.4% | 26.7% | 12.5% | 12.3% | 4.1% | 0.9% |

The membership precompute is 0.0-0.1% of a fit. `predict(X)` on the training set costs 1.3 to 5.2 candidate
evaluations. The optimizer share (pymoo's operators and `_run_ga_loop`, `evolutionary_backends.py`) belongs to
another auditor's file; it is the second largest item below about 1,000 samples.

The exact changes of REG-01, REG-03 and REG-08 together, replayed on the populations of seeded crisp additive
fits (`bgpy -B -u profiles/regression_combined.py <n> <d> <gens> <pop> [nAnts]`, `profiles/regression_combined.txt`):
the fitness arrays are the same bytes as `FitRuleBaseRegression._evaluate` returns for every population (20/20,
6/6, 30/30, 20/20), and `_evaluate` library/prototype = 1.54 (1000x8), 1.56 (10000x8), 2.18 (200x8), 1.79
(1000x8 with 2 antecedents); with each distinct rule of a population gathered once (the in-population half of
REG-02) 2.03, 1.80, 2.19, 2.04 (efficiency cores, provisional; a replay of the objective, not a complete fit).

### How much of the classifier's campaign the regression path uses

The regression objective was written object-free from the start (module docstring), so it has the design of
A04 and the table of A02/A03, in its own implementation, and none of the reuse or batching work. The module
imports nothing from `_fitness.py`, `_array_fitness.py`, `_population_fitness.py` or `_streamed_fitness.py`.

One fact decides what can be reused directly. The firing matrix of both regression routes is a transposed view
(`F_CONTIGUOUS`, measured), and the crisp denominator `np.sum(firing, axis=1)` (801) therefore adds the rule
columns left to right. A C-ordered firing matrix with the same values gives different row sums (109 of 1000
rows in `profiles/regression_layout_identity.txt`) and `firing @ consequents` on the transposed view differs
from the product on the C-ordered copy the code makes with `firing[covered]`. Every classifier helper that
assembles firing (`rules._gather_firing_from_arrays`, `_array_fitness._cached_firing`,
`_population_fitness._firing_population`) returns a C-ordered `(samples, rules)` array. They would change the
regression objective in the last bits unless the caller keeps the layout, which is a seeded-search change.

| ID | In the regression path? | Reuse the classifier's code? | What stands in the way | Finding |
| --- | --- | --- | --- | --- |
| A01 gathered firing kernel | Own version: fancy index on the 3-D tensor (731-733, 784-785) | No: `rules._gather_firing_from_arrays` / `_gather_from_packed` return a C-ordered array and `np.prod` over a gathered `(samples, rules, width)` block | Layout (above). The regression's own kernel is also the slower form of the same gather | REG-01 |
| A02 scratch reuse, packed table | Table: yes (`_precompute`, 629, once per problem). Scratch reuse: no, every candidate allocates firing, the `firing[covered]` copy, a winner matrix (sufficient) or a samples x sets x universe block (Mamdani) | `rules.pack_membership_table` could replace `_membership_array` (it packs only real terms, so it is smaller for unequal term counts) but only together with A01 | The table is not the cost (0.0-0.1% of a fit); the temporaries are | REG-04, REG-05, REG-07 |
| A03 fit-local metadata | Yes: `n_lv`, `_dont_care`, `_target_ss`, `y_mean`, `_universe`, `_feature_gather_index` are built once (594-659). No normalization bounds are needed (partitions are always fixed) | Nothing to reuse | Nothing | none |
| A04 object-free decode and score | Yes, by design; the object decoder (`_construct_ruleBase`, 1152) runs once, for the final model | No: `_array_fitness.decode_rule_arrays` remaps out-of-range terms, drops duplicates per class and orders class-major; the regression keeps duplicates in chromosome order and an invalid slot writes nothing (`_slot_conditions`, 104) | Different chromosome semantics. The regression decode is still per candidate: 20-25% of `_evaluate` at 1,000 samples | REG-03 |
| A05 memberships straight into the table | Not applicable to the antecedents (fixed, precomputed). The Mamdani output curves are evolved and evaluated per candidate, one Python call per output set (767-771) | No (`fs.trapezoidal_membership` is already what it calls) | A05 measured the vectorised trapezoid slower over samples; here the axis is 101 universe points and 3 sets, so the cost is call overhead, 0.6-3.9% of `_evaluate` | REG-13 |
| A06 grouped dominance reductions | Not applicable: no dominance scores. The Mamdani aggregation already groups rules by output set (481-484) | - | - | none |
| A07 class masks, label layout | Not applicable: no labels | - | - | none |
| A08 pruning masks and penalties on arrays | Not applicable: the regression objective has no pruning and no penalties; the active-rule mask is already an array (685, 713) | - | - | REG-09 for the repeat detection |
| A09 degenerate candidates | Absent. A candidate without active rules still gathers and reduces | Not the code, the idea: with no active rule every prediction is `y_mean` and `_fitness` returns exactly `0.0` (or `1.0` for a constant target) | Almost never happens with 30 rules x 4 slots, so the gain is negligible | REG-14 |
| A10 finalization reuse | Not applicable: finalization is one decode, no metrics, no pruning | - | - | none |
| B02 genotype memo | Absent | Yes: `_fitness._FitnessCache` is objective-agnostic (key = dtype + bytes, value = float). `_fitness_cache_scope` is not: it also installs `_firing_cache`, `_route_probe` and `_torch_route`, which mean something only to `FitRuleBase` | A scope of its own in `BaseFuzzyRulesRegressor.fit` (or a generalised scope). Keys must be the rounded integer genes | REG-06 |
| B03 in-population repeats | Absent | Yes: the body of `FitRuleBase._cached_population` (evolutionary_fit.py:2330) uses only the cache and a scoring callable; it has to move out of `FitRuleBase` (to `_problem.Problem` or `_fitness.py`) | Only the method's location | REG-06 |
| B04 firing-column cache | Absent, although the regression is always eligible (partitions never change) | Partly: the `_FiringCache` class and `_ConditionRows.row_keys()` yes; `_array_fitness._cached_firing` no (C-ordered assembly) | Layout; and the 8 MiB budget holds only 104 columns at 10,000 samples | REG-02 |
| C01 population batching | Absent on the NumPy route (Python loop at 824-827). The PyTorch route batches populations, but in float32 and only under EvoX | No: `_population_fitness.score_population` is the classification objective end to end, and `_decode_population` has the classifier's decode semantics | The pieces the regression needs are its own: `_slot_conditions` already accepts leading axes (REG-03) and distinct rule columns can be gathered once per population (REG-02). The reductions must stay per candidate to keep the bits | REG-02, REG-03 |
| C03 streamed evaluator | Absent on the NumPy route; the PyTorch route chunks samples (float32, chunk sums added in order, its own definition) | Partly: `_streamed_fitness._SumLayout` and `_StreamingSum` reproduce a contiguous pairwise sum across batches, which is what `np.sum((y - prediction) ** 2)` (816) needs; `score_candidate` there is classification only | The regression needs one pass and one streamed sum, far less than the classifier's three passes, but whether BLAS gives the same `firing[covered] @ consequents` row by row on a block of samples as on all of them is unconfirmed | REG-15 |

### REG-01: gather the firing columns with `take` on a (terms, samples) table
- Where: `evolutionary_fit_regression.py`:731-733 `FitRuleBaseRegression._condition_firing`; 784-785 `_fast_predict` (dense route); table built at 635-648 `_precompute`.
- Now: each slot runs `self._membership_array[:, features[:, slot], codes[:, slot]]`: advanced indexing with a slice on the sample axis of a `(n, d, T+1)` array, which NumPy executes as R strided column copies (stride `d * (T+1) * 8` bytes) through the general index machinery. Cost n x R x nAnts element reads at the worst stride, per candidate. The dense route (small n) gathers `(n, R, d)` and reduces it with `np.prod`.
- Change: keep, next to (or instead of) the tensor, a C-contiguous `(d * (T+1), n)` table (`self._membership_array.reshape(n, -1).T` copied once), compute `flat = features * (T+1) + codes` per slot, and run `out = np.take(table, flat[:, 0], axis=0)`; `out *= np.take(table, flat[:, slot], axis=0)`; `firing = out.T`. Rows of the table are contiguous, so each gathered column is a `memcpy`. Use it for every problem size (the dense route then has no reason to exist).
- Class: bit-identical. The same memberships are multiplied in the same slot order, and `out.T` has the layout the code has today (transposed view of a C-ordered `(R, n)` buffer), so the later row sum and product see the same memory order. Measured: values equal, layout equal and row sums equal for 12/12 candidates at each of n = 1,000, 10,000, 40,000.
- Evidence: measured (`bgpy -B profiles/regression_layout_identity.py`, section 5; `profiles/regression_layout_identity.txt`). Firing is 43% of `_evaluate` at 1000x8 and 65% at 10000x8 (stage table). Firing stage old/new = 3.9 at n=1,000, 2.2 at n=10,000, 5.7 at n=40,000 (efficiency cores, provisional).
- Matters when: every NumPy regression fit; most above a few thousand samples, where firing is two thirds of the objective. No benchmark learner.
- Effort / risk: S; the table doubles the membership memory unless the 3-D tensor is dropped (the PyTorch route builds its device tensor from it, 932, and can reshape the table instead). `n_lv` differs per feature: the padding columns stay unused, as now.
- Verify: `_fast_predict(chromosome).tobytes()` old against new on random and on seeded-fit chromosomes for both routes, all rule modes and both consequent types, plus equality of a whole seeded fit (`best_chromosome_`, `performance_`). Time `_condition_firing` and the complete fit.

### REG-02: keep firing columns between candidates and gather each distinct rule once per population (B04, C01)
- Where: `evolutionary_fit_regression.py`:819-828 `_evaluate`, 720-734 `_condition_firing`, 774-787 `_fast_predict`.
- Now: every candidate recomputes the firing column of each of its rules, n x nAnts multiplications per rule. The partitions never change during a fit, so a rule's column depends only on its conditions.
- Change: key each active rule by its condition row (`np.concatenate((features, codes), axis=1)` row bytes, as `rules._ConditionRows.row_keys()` builds them) and (a) within a population, gather each distinct row once and assemble every candidate's `(R, n)` buffer from those columns; (b) across populations, keep the columns in a fit-local LRU (`_fitness._FiringCache`), installed and discarded in `BaseFuzzyRulesRegressor.fit` around `backend.optimize`. Assemble into a C-ordered `(R, n)` buffer and hand `buffer.T` on, never a C-ordered `(n, R)` array (see the layout note above). Size the budget from n (for example columns for a few populations of distinct rules) instead of the classifier's fixed 8 MiB.
- Class: bit-identical. A column is the same elementwise product whichever other rules are gathered with it; with the transposed assembly the row sum and the product run in the same order. Measured: predictions identical to the library's for 1500/1500 candidates (1000x8), 400/400 (10000x8), 1500/1500 (1000x40) replayed from seeded fits.
- Evidence: measured. Reuse rates (`bgpy -B profiles/regression_reuse_rates.py <n> <d> <gens> <pop> [rules] [ants] [mode]`, `profiles/regression_reuse_rates.txt`): of the active rule columns scored, 93.9% (1000x8, 4 antecedents, pop 50, 50 generations), 99.9% (the benchmark script's 2 antecedents, pop 80, 150 generations, both rule modes) and 53.3% (10000x8, where 8 MiB hold 104 columns; 91.0% had been seen at some earlier point) were already in an 8 MiB LRU; 83.6%, 97-98% and 69.3% repeated a column of their own population. Prototype (`bgpy -B profiles/regression_firing_cache.py <n> <d> <gens> <pop>`, `profiles/regression_firing_cache.txt`): firing stage library/cached = 1.72 at 1000x8 (89.8% hits), 1.15 at 1000x40 (65.4%), 1.05 at 10000x8 (15.7% hits with 104 columns); whole objective 1.17, 1.10, 1.03 (efficiency cores, provisional). The prototype still gathered misses with the slow kernel of REG-01 and did no in-population sharing.
- Matters when: fits with few antecedents per rule or few features (the rule space is small and saturates: 99.9% hits at 2 antecedents), long runs, small and medium n. At large n the gain depends on a budget of tens of MiB.
- Effort / risk: M; memory n x 8 bytes per kept column; the cache must be fit-local and cleared on return or exception, as the classifier's is (`LLM/DEVELOPMENT.md`). With REG-01 a miss is cheap, so measure the two together before keeping both: the copy of a cached column costs about what a one-condition gather does.
- Verify: replay recorded populations of seeded fits and compare `_fast_predict` bytes (the script does this); complete seeded fits equal with the cache on and off; peak RSS.

### REG-03: decode the whole population at once (C01, first half)
- Where: `evolutionary_fit_regression.py`:692-711 `_rule_conditions`, 104-130 `_slot_conditions`, 662-683 `_rule_term_matrix`, 776 and 699 (the genes are rounded and validated twice per candidate), 824-827 `_evaluate`.
- Now: per candidate about twenty small NumPy calls (two stable argsorts, four `take_along_axis`, `where`, `clip`, `rint`, two contiguous copies) on a 30 x 4 array, whose cost is call overhead, not data: 240 us of a 1,000 us candidate on the efficiency cores. `np.rint(...).astype(int)` and the shape check run in `_fast_predict` and again in `_rule_conditions`.
- Change: in `_evaluate`, round the population once, reshape the feature and term genes to `(P, R, nAnts)`, compute `valid` and call `_slot_conditions` once (it already sorts along the last axis and accepts leading axes). Decode the consequents for the population in one expression. Each candidate then indexes its rows. The width is the population's largest condition count instead of the candidate's; a candidate with fewer conditions gets extra empty slots, which multiply by the exact ones of the don't-care column.
- Class: bit-identical. Same integer arithmetic; an extra empty slot multiplies by 1.0 exactly. Measured: the population decode equals the per-candidate decode, padded with -1, for 50/50 candidates.
- Evidence: measured (`profiles/regression_layout_identity.py`, section 4): decode time per-candidate/batched = 12.6 (efficiency cores, provisional); decode is 24.1% of `_evaluate` at 1000x8, 24.9% at 200x8, 3.4% at 10000x8 (stage table).
- Matters when: small and medium n (up to a few thousand samples), where the decode is a quarter of the objective; irrelevant at 10^4 samples and above.
- Effort / risk: S; `_fast_predict(chromosome)` must stay as the single-candidate entry point (tests and `_construct_ruleBase` use the per-candidate decoders). With a wider common width the gather does one more slot for the narrower candidates; trim per candidate if that shows.
- Verify: fitness vector of recorded populations old against new, bytes; a seeded fit end to end.

### REG-04: Mamdani aggregation with a running maximum instead of a samples x sets x universe block
- Where: `evolutionary_fit_regression.py`:486 `_mamdani_defuzzify` (called per candidate at 792 and by `RuleBaseT1MamdaniRegression.inference`, 444, for every `predict`).
- Now: `np.minimum(output_curves[None, :, :], set_firing[:, :, None]).max(axis=1)` builds an `(n, n_output_lvs, n_universe_points)` float64 block (n x 3 x 101 x 8 bytes: 2.4 kB per sample, 194 MB at 80,000 samples) per candidate and reduces it. It is 46-50% of `_evaluate` for `consequent_type='fuzzy'`. `predict` does the same on all its rows at once, unblocked.
- Change: loop over the output sets that some rule names; `clipped = np.minimum(curve[None, :], set_firing[:, s, None])`; `aggregated = clipped` for the first, `np.maximum(aggregated, clipped, out=aggregated)` for the others. A set no rule names contributes `min(curve, 0) = 0`, which never raises a maximum of non-negative values, so it is skipped.
- Class: bit-identical. `min` and `max` are exact and order-safe; `aggregated` keeps its C-ordered `(n, universe)` layout, so `aggregated.sum(axis=1)` and the product with the universe are unchanged. Measured: predictions identical for 12/12 candidates at n = 1,000 and n = 10,000.
- Evidence: measured (`profiles/regression_layout_identity.py`, section 6): `_mamdani_defuzzify` old/new = 1.84 at n=1,000 and 1.25 at n=10,000 (efficiency cores, provisional). Peak memory per candidate falls from n x sets x universe to n x universe.
- Matters when: every Mamdani regression fit and every Mamdani `predict`; the memory matters from about 10^5 samples.
- Effort / risk: S; none beyond the empty-set case (all rules inactive: `aggregated` must be zeros so every sample falls back to the mean).
- Verify: `_mamdani_defuzzify` bytes old against new over random chromosomes including ones with unused output sets and with no active rule; time the function.

### REG-05: sufficient mode without the samples x rules winner matrix
- Where: `evolutionary_fit_regression.py`:80-86 `_apply_rule_mode`, then 801-809 in `_fast_predict` (and 347-363 in `RuleBaseT1Regression.inference`).
- Now: the winner of each sample is scattered into a zero `(n, R)` matrix, which is then row-summed, copied by `firing[covered]`, multiplied by the consequents and divided: three passes over n x R values that are all zero except one per row. `_apply_rule_mode` alone is 20.1% of `_evaluate` in sufficient mode.
- Change: for crisp consequents keep the winner as two length-n vectors. `strongest = raw.argmax(axis=1)`; `peak = raw[rows, strongest]`; `covered = (peak > tolerance) & (peak > 1e-10)`; `prediction[covered] = np.clip((peak[covered] * consequents[strongest[covered]]) / peak[covered], lo, hi)`.
- Class: bit-identical on this machine, by test. The row sum of a row with one non-zero is that value, and the product adds exact zeros to `peak * consequent`; the division by `peak` is kept, since `(p * c) / p` is not always `c`. Measured: 300/300 candidates identical. The product is a BLAS call today, so confirm on the Linux BLAS as well.
- Evidence: measured (`profiles/regression_layout_identity.py`, section 3): the stage from rule mode to clip, old/new = 1.9 (efficiency cores, provisional); that stage is about 36% of `_evaluate` in sufficient mode (rule mode 20.1%, row sum 3.3%, copy 6.9%, matmul 1.8%, clip 3.7%).
- Matters when: `rule_mode='sufficient'` with crisp consequents. The Mamdani path needs the matrix form only for the per-set maximum, where the same two vectors and the winner's output set give `set_firing` directly (not measured).
- Effort / risk: S; the public `_apply_rule_mode` stays for the rule-base classes.
- Verify: `_fast_predict` bytes in sufficient mode for tolerances 0, 0.05 and 0.3 (uncovered rows present); a seeded fit end to end.

### REG-06: memoise repeated genotypes, across and within populations (B02, B03)
- Where: `evolutionary_fit_regression.py`:819-828 `_evaluate`; scope around 1413-1424 in `fit`.
- Now: every chromosome pymoo submits is scored, including exact repeats of chromosomes scored a generation earlier (the regressor runs with crossover probability 0.9, so repeats are rarer than in the classifier).
- Change: reuse `_fitness._FitnessCache` (capacity `max(256, 4 x pop_size)`) keyed by the rounded integer chromosome, and the first-occurrence logic of `FitRuleBase._cached_population` (evolutionary_fit.py:2330), moved to a shared place. Install the cache for the duration of `backend.optimize` and drop it afterwards.
- Class: bit-identical. The objective is a deterministic function of the rounded genes; the number and order of random draws do not involve the objective.
- Evidence: measured (`profiles/regression_reuse_rates.txt`): a genotype was in a 4-population LRU or earlier in its own population for 10.5% of the evaluations (1000x8, pop 50, 50 generations), 12.5% and 11.2% (pop 80, 150 generations, additive and sufficient) and 8.6% (10000x8, 20 generations); 1.0-2.5% repeat inside their own population. The rate rises during a run (4% to 12% from the first to the last third at 10000x8). An unbounded cache adds at most one point.
- Matters when: all NumPy regression fits; the saving is the hit rate, about a tenth of `_evaluate`, independent of n.
- Effort / risk: S; the PyTorch route (`_evaluate_torch_population`) bypasses it; the cache must not outlive the fit.
- Verify: the sequence of fitness arrays of a seeded fit with and without the cache; `algorithm.evaluator.n_eval` unchanged.

### REG-07: the `firing[covered]` copy before the product
- Where: `evolutionary_fit_regression.py`:804 `_fast_predict` (and 353-355 in `RuleBaseT1Regression.inference`).
- Now: `firing[covered]` copies the covered rows of the n x R firing matrix out of the transposed buffer (the cache-unfriendly direction) for every candidate: 9.4% of `_evaluate` at 1000x8 and 14.9% at 10000x8. It is a real selection: during a seeded search almost no candidate covers every row (2 of 84 and 1 of 72 sampled candidates with 4 antecedents).
- Change: only one option saves time. (a) `numerator = firing @ consequents` on the view, then index the length-n result. Two exact options were measured and rejected: (b) build `firing` C-ordered `(n, R)`, add the columns left to right for the denominator (the order today's row sum has) and skip the copy when every row is covered; (c) make the same C-ordered copy another way (`np.take` with row indexes, `np.compress`, a selection on the `(R, n)` buffer followed by a transposing copy).
- Class: (a) rounding-only. Measured: the product on the transposed view differs from the product on the copy for 300/300 additive candidates (largest prediction difference 1.1e-14, and the fitness float changes for 51 of the 300, so tournaments between near-equal candidates can flip and seeded fits change); in sufficient mode it is identical for 300/300, where REG-05 removes the matrix anyway. (b) and (c) bit-identical, measured (84/84, 72/72, 72/72 and 84/84 predictions for (b); same bytes and same product for every variant of (c)).
- Evidence: measured. Shares: stage table. (a): `bgpy -B -u profiles/regression_view_product.py` (`profiles/regression_view_product.txt`). (b): `profiles/regression_combined.py`, line "REG-07(b)": `_fast_predict` library/this = 0.78, 0.68, 0.67, 0.72, that is slower, because the C-ordered gather and the 30 column additions cost more than the copy they avoid (efficiency cores, provisional). (c): `bgpy -B -u profiles/regression_row_copy.py` (`profiles/regression_row_copy.txt`): between 0.77 and 1.55 times the time of `firing[covered]` depending on n, no consistent winner.
- Matters when: crisp additive fits, all n; the share grows with n.
- Effort / risk: S for (a), which changes seeded fits and needs a decision; nothing exact to implement.
- Verify: (a) cannot be verified as identical; report the largest prediction difference and compare held-out quality over seeds.

### REG-08: clip the quotient before the masked assignment
- Where: `evolutionary_fit_regression.py`:804-809 `_fast_predict`; 353-363 `RuleBaseT1Regression.inference`.
- Now: `prediction[covered] = quotient`, then `prediction[covered] = np.clip(prediction[covered], lo, hi)`: two masked writes and one masked read of n values, plus `np.any(covered)`. 4.2% of `_evaluate` at 1000x8, 6.5% at 200x8.
- Change: `prediction[covered] = np.clip(numerator / denominator[covered], lo, hi)` when any row is covered (the min and max of the active consequents are needed only then).
- Class: bit-identical: the same elementwise division and clip on the same values.
- Evidence: measured share (stage table, "clip"); the saving itself was not timed.
- Matters when: crisp consequents, small n mostly.
- Effort / risk: S; none.
- Verify: `_fast_predict` bytes.

### REG-09: repeated-rule detection for `unique_antecedents` from row keys
- Where: `evolutionary_fit_regression.py`:137-152 `_repeated_rows`, called from 717 `_condition_active_mask` and 689 `_active_rule_mask`.
- Now: for 30 rules the pairwise branch builds a `(R, R, 2 x width)` comparison, a `tril` and an `any` per candidate: 12.7% of `_evaluate` at 1000x8 with `unique_antecedents=True` (0.7% without).
- Change: with REG-02 the row keys exist already; `seen.setdefault(key, index) != index` marks a repeat. Without REG-02, with REG-03, run one comparison for the whole population (`(P, R, R, W)` is still under a megabyte at the default sizes) instead of P small ones.
- Class: bit-identical: the same set of repeated rows (first occurrence kept).
- Evidence: measured share (stage table, column "crisp additive unique"); the alternative was not timed.
- Matters when: `unique_antecedents=True` only.
- Effort / risk: S.
- Verify: the active masks equal for recorded populations.

### REG-10: `predict` validates X three times and walks the rules in Python
- Where: `evolutionary_fit_regression.py`:1453 `BaseFuzzyRulesRegressor.predict`, 342 and 435 `inference`, 258 `compute_rule_antecedent_memberships` (each calls `_as_2d_float_array`, 31-47, with a full `np.isfinite` scan); 269-280 the per-rule loop; 443 a Python list comprehension over the rules for the consequent indexes.
- Now: three conversions and three finiteness scans of X per `predict`; then for each rule an `(n, conditions)` array of ones is allocated, filled column by column and reduced with the t-norm. `rules._used_antecedents_memberships` evaluates every term of each used feature. A `predict` on the training rows costs 1.3-5.2 candidate evaluations (stage profile), although it computes what one candidate evaluation computes.
- Change: validate once in the estimator and pass a private flag down; for the default product t-norm and unmodified rules, pack the used features' memberships into a `(terms, n)` table and gather as in REG-01, writing into a C-ordered `(n, R)` result as today.
- Class: bit-identical if the result keeps today's C-ordered `(n, R)` layout: `np.prod` over a contiguous row multiplies left to right, as the slot-by-slot product does, and the later row sum sees the same layout. Not measured. Do not share the search's buffer with `predict`: the two already differ in the last bits today (`model.predict(X)` equals the search's prediction of the best chromosome in 912/1000, 9115/10000, 167/200 and 779/1000 rows, largest difference 7e-15, `profiles/regression_combined.txt`), because `predict` sums a C-ordered row pairwise and the search adds the columns left to right. Either order can be kept, but a change that makes them one changes `predict` or the search.
- Evidence: measured cost of `predict` relative to a candidate (stage profile, last line of each output); the change itself is code reading only.
- Matters when: scoring loops that call `predict`/`score` many times (cross-validation, permutation tests on a regressor), wide X.
- Effort / risk: S for the validation, M for the gather; custom t-norms and modifiers keep the loop.
- Verify: `rule_base.predict(X).tobytes()` old against new on fitted models of both consequent types and rule modes, dense and sparse rules.

### REG-11: the PyTorch objective does work it does not use (code reading only)
- Where: `evolutionary_fit_regression.py`:1140-1142, 1044 and 1057, 1084, 1042 with 909 and 867, in `_evaluate_torch_population`.
- Now: (a) `torch.isclose(prediction, expected).all(dim=1)` runs for every population batch and sample chunk, and its result is read only when `_target_ss <= 0` (1144), that is for a constant target. (b) With dense rules the batch is decoded twice: `_torch_rule_conditions` (1044, a sort per rule) only to get `active_rules` and the repeats, then `_torch_rule_terms` (1057). (c) `membership[sample_start:sample_end].permute(1, 2, 0)` (1084) makes every gather read a strided view. (d) the batch is rounded and cast three times.
- Change: (a) compute `constant_target_match` only when `self._target_ss <= 0`. (b) for dense rules without `unique_antecedents`, take `active_rules = (rule_terms != self._dont_care).any(dim=2)` and skip the condition decode. (c) keep a contiguous `(d, T+1, n)` copy in `_torch_tensors` and slice its last axis. (d) round once.
- Class: bit-identical for (a), (b), (d): unused or equal integer results. (c) gathers the same float32 values into the same shapes; the reductions that follow are unchanged, so it is expected identical, unconfirmed.
- Evidence: code reading only (no CUDA device on this machine, and the EvoX route was not run).
- Matters when: `backend='evox'` fits; (a) saves one comparison pass over population x samples per chunk.
- Effort / risk: S; (c) doubles the device copy of the memberships unless the original is dropped.
- Verify: `_evaluate_torch_population(population)` bytes on CPU tensors old against new, dense and sparse, both consequent types; `tests/test_sparse_regression_torch.py`.

### REG-12: independent candidates on threads
- Where: `evolutionary_fit_regression.py`:824-827 `_evaluate`.
- Now: candidates are scored one after another on one core. They share only read-only arrays.
- Change: score the candidates of a population on a small thread pool owned by the fit. The gather, the products, the sums and the BLAS product release the GIL; the decode does not, so do REG-03 first.
- Class: bit-identical: each candidate's arithmetic is untouched and results are written back by index.
- Evidence: code reading only (the audit's interpreter is pinned to one thread). At 10000x8, 97% of the fit is `_evaluate` and about 85% of that is inside NumPy/BLAS calls (stage table).
- Matters when: n above a few thousand; useless below, where Python overhead dominates.
- Effort / risk: M; nested BLAS threads, the fit-local caches of REG-02/REG-06 need a lock or per-population merging, pool lifetime (the classifier's C07 rules).
- Verify: fitness arrays identical with 1 and k threads; wall time at several n.

### REG-13: Mamdani output curves: one Python call per output set per candidate
- Where: `evolutionary_fit_regression.py`:764-772 `_decode_output_curves`.
- Now: `fs.trapezoidal_membership(self._universe, params[ix])` is called once per output set (3) per candidate over 101 universe points: 3.9% of `_evaluate` at 1000x8, 0.6% at 10000x8. The curves depend on `4 * n_output_lvs` genes only.
- Change: memoise the curves by the bytes of those genes for the fit (a dict lookup against three membership evaluations), or evaluate all sets in one broadcast expression that reproduces `trapezoidal_membership`'s singleton and vertical-edge rules exactly.
- Class: bit-identical for the memo. The broadcast form is bit-identical only if it repeats the same operations in the same order, including the epsilon shifts; A05 found the vectorised trapezoid slower over samples, but there the axis was the samples and here it is 101 points.
- Evidence: measured share (stage table); hit rate of the memo not measured.
- Matters when: Mamdani fits at small n.
- Effort / risk: S for the memo; M for the broadcast (the edge cases).
- Verify: `_decode_output_curves` bytes over random chromosomes including sorted-equal breakpoints.

### REG-14: candidates without an active rule (A09)
- Where: `evolutionary_fit_regression.py`:786-810 `_fast_predict`, 812-817 `_fitness`.
- Now: when no rule is active the code still gathers, zeroes, sums and builds a prediction equal to `y_mean` everywhere.
- Change: return the mean prediction (or the fitness `0.0`, `1.0` for a constant target) as soon as `active_rules` has no true entry.
- Class: bit-identical: the residual sum of the mean prediction is computed by the same expression as `_target_ss` (652, 816), so the fitness is exactly `1 - x/x = 0.0`.
- Evidence: code reading only. With 30 rules of 4 slots a chromosome with no valid slot at all is practically never sampled, so the expected gain is nil; listed because the classifier has the shortcut (A09).
- Matters when: `nRules` of 1 or 2 with `unique_antecedents`.
- Effort / risk: S.
- Verify: unit test with an all-don't-care chromosome.

### REG-15: memory per candidate and a streamed objective (C03)
- Where: `evolutionary_fit_regression.py`:731-734, 84, 804, 486, 635.
- Now, per candidate: firing n x R, the `firing[covered]` copy n x R, in sufficient mode a winner matrix n x R, for Mamdani n x sets x universe (REG-04). Fixed: the membership tensor n x d x (T+1) x 8 bytes (640 MB at 100,000 x 200 with 3 terms), padded to the largest term count. Nothing grows with the population on the NumPy route.
- Change: nothing is needed for speed at the sizes measured. For very large n, score a candidate in blocks of samples: predictions are independent per sample, and the only reduction across samples is `np.sum((y - prediction) ** 2)` (816), which `_streamed_fitness._SumLayout` / `_StreamingSum` can reproduce in NumPy's order.
- Class: bit-identical, unconfirmed. The residual sum is reproducible exactly (that is what the classifier's C03 does). Whether `firing[covered] @ consequents` gives the same value for a row inside a block as inside the whole matrix depends on the BLAS kernel and was not tested; if it does not, the change is rounding-only.
- Evidence: code reading only.
- Matters when: n of 10^6 and above, or wide data where the membership tensor does not fit.
- Effort / risk: M.
- Verify: fitness bytes with and without blocks over several block sizes on the target BLAS.

### REG-16: numerics-changing options (listed, not recommended as exact)
- Where: `evolutionary_fit_regression.py`:819-828, 801-804, 635, 1423, 553.
- Now: float64 NumPy, one candidate at a time, all samples, no early stopping (`patience=None` is hard-coded at 1423), 101 universe points.
- Change, each on its own: (a) score a population of crisp additive candidates with two BLAS products, `F_unique @ C` and `F_unique @ M`, where `F_unique` holds the population's distinct rule columns (69-98% of the columns repeat within a population, REG-02), `C` the summed consequents and `M` the multiplicities per candidate; (b) float32 memberships and firing; (c) growing training subsets as the classifier's `initial_data_fraction`; (d) expose `patience`; (e) fewer universe points; (f) on the PyTorch route, gather only the conditions for dense rules too (1085-1093 instead of 1095-1096), so that the work per candidate and sample grows with rules x `nAnts` instead of rules x features.
- Class: (a), (b) and (f) rounding-only (different summation or multiplication order, or precision; near-ties in the tournament can flip, so seeded fits change; for (f) the file states that the two formats "agree up to float32 rounding" and `LLM/DEVELOPMENT.md` records that the dense gather was kept on purpose so that seeded EvoX fits stay as they were); (c), (d), (e) method change.
- Evidence: code reading only, except the repeat rate behind (a).
- Matters when: (a) small and medium n with many repeated rules; (c) large n.
- Effort / risk: M for (a); the others S to M. All need a decision, not a parity test.
- Verify: quality against time on held-out data over seeds, not identity.

### REG-17: `sklearn.metrics` is imported for one call in `score`, and again through `utils`
- Where: `evolutionary_fit_regression.py`:21 (`from sklearn.metrics import r2_score`, used only at 1460) and 26 (`from . import utils`, used only at 1376), which reaches `utils.py`:22 and `eval_rules.py`:7 (`from sklearn.metrics import ...`; other auditors' files).
- Now: importing the module imports `sklearn.metrics`, 4.7% of the module's import time. The rest is `sklearn.base` (62%, needed for the estimator base classes), pandas (26%, used at 33, 1358 and 1449 and also imported by `fuzzy_sets.py`) and NumPy (5%). pymoo and PyTorch are already imported lazily by the backends.
- Change: import `r2_score` inside `score`. On its own this saves nothing: `import ex_fuzzy.utils` alone loads `sklearn.metrics` through `eval_rules` (checked in `sys.modules`). The 4.7% goes only if `eval_rules.py`:7 is deferred as well, or `utils` is imported inside `fit`.
- Class: bit-identical: the same functions are called.
- Evidence: measured (`bgpy -B -X importtime -c "import ex_fuzzy.evolutionary_fit_regression"`, `profiles/regression_importtime_evolutionary_fit_regression.txt`, summary in `profiles/regression_importtime_summary.txt`; cold start on the efficiency cores, shares only). `-X importtime` does not list the submodules that the package's lazy `__getattr__` loads (`fuzzy_sets`, `rules`, `utils`, `eval_rules`, `evolutionary_backends`); their own time is inside the 0.3% "self" time of the module, and what they import is listed.
- Matters when: short-lived processes that fit or load a regressor and never call `score`. Small.
- Effort / risk: S; touches two other files to have any effect.
- Verify: `'sklearn.metrics' in sys.modules` is false after `import ex_fuzzy.evolutionary_fit_regression`.

Nothing found:
- Exact algorithmic, beyond the findings: the Mamdani row copy `aggregated[covered]` (490) can be skipped only when every row is covered (same bytes, 2/2 and 1/1), which happens for 2 of 180 and 1 of 45 candidates of a seeded fit (`profiles/regression_mamdani_copy.txt`), so it is not worth a branch; `_precompute` (629-660) runs once and is 0.0-0.1% of a fit; `_construct_ruleBase` (1152) runs once; `_RegressionRuleBase.__init__` (212-223) validates rules x features in Python once per model, negligible at benchmark sizes; `fit` validates X and y twice (1362-1363, then 562-563), two extra scans per fit, negligible.
- Least squares / matrix solves: there are none in this file; the consequents are genes.
- Compiled: after REG-01 to REG-05 the remaining per-candidate work is `memcpy`-like gathers, elementwise products and one BLAS call; no loop was found that only a compiled kernel would fix. A Cython kernel fusing gather, product and row sum would have to reproduce the left-to-right column sum, which is easy, and the BLAS product, which is not.
- Startup, beyond REG-17: nothing runs at import besides the imports; the module-level constants are scalars. `get_backend` builds only the backend that was asked for.
- `benchmarks/benchmark_regression_unique_antecedents.py` records no speed finding: it compares rule counts and R-squared with `unique_antecedents` off and on (no timing, by its own docstring).

## ex_fuzzy/rule_mixture.py (485 lines)

Checked: all six categories. Read in full: `check_inference`, `rule_firing`, `antecedent_keys`, `rule_keys`,
`RuleMixture` (`fit`, `scores`, `contributions`, `softmax`, `predict`, `weight_spread`, `describe`),
`mixture_effects`, `remove_rules_at`, `prune_by_mixture`, `antecedent_text`, `MixtureObjective` (`score`,
`_penalized`); and its callers `evolutionary_fit._MixtureSearchProblem._evaluate` (2813) and
`BaseFuzzyRulesClassifier._fit_mixture_indexes` (1224).

What it fits: an L2-regularised multinomial logistic regression of the class on the `(samples, rules)` firing
matrix, by L-BFGS-B from zero weights (238). No closed-form solve. It runs once per fitted model with
`inference='mixture'` and, with `mixture_search=True`, once or twice per candidate of the genetic search.

Hot paths: with `mixture_search`, per candidate: object decode (`_construct_ruleBase`), memo lookup by a digest
of the decoded rules (442), firing of all rules (388), `np.unique` of the firing rows (206), about 50-80
objective evaluations of L-BFGS-B (220-230), the effects, and for a pruned candidate a second fit from zero
(398). Per objective evaluation: one `(U, F) @ (F, K)` product, `exp`, `log`, one `(F, U) @ (U, K)` product.

Measured (`bgpy -B profiles/regression_mixture_profile.py search <n> <d> <gens> <pop> [pruning]` and `... fit
<n> <rules> <classes> [crisp share]`, output `profiles/regression_mixture_profile.txt`; cumulative cProfile
shares of `BaseFuzzyRulesClassifier.fit`, 3 classes, 15 rules, 3 antecedents, population 20; nested rows must
not be added):

| Share of the fit | n=600, 12 generations | n=4000, 6 generations | n=600, `mixture_pruning='winning_rule'` |
| --- | ---: | ---: | ---: |
| `_MixtureSearchProblem._evaluate` | 86.1% | 88.8% | 87.9% |
| `RuleMixture.fit` | 64.2% | 87.0% | 52.0% |
| SciPy `minimize` (L-BFGS-B) | 57.8% | 76.6% | 47.1% |
| `objective` (loss and gradient) | 37.8% | 65.0% | 31.7% |
| object decode `_construct_ruleBase` | 17.1% | 3.9% | 20.8% |
| `np.unique(firing, axis=0)` | 5.3% | 10.2% | 4.2% |
| firing (`compute_firing_strengths`) | 4.7% | 2.6% | 6.4% |
| `score_rulebase` (winning-rule pruning) | - | - | 9.1% |
| memo key, `antecedent_keys`, `remove_rules_at`, `np.add.at`, `_penalized` | under 1.5% together | under 1% | under 1.5% |

L-BFGS-B evaluated the objective 48 times per fit at n=600 and 79 times at n=4000. One candidate in nine needed
the second fit (70 fits for 63 pruned candidates; 40 for 38). SciPy's own driver (the difference between the
`minimize` and `objective` rows) is 12-20% of the fit. The grid does not run the mixture; no grid record.

### REG-18: the memo of `mixture_search` ignores the fuzzy partitions (wrong scores; bug, recorded not fixed)
- Where: `rule_mixture.py`:442-444 and 468-469 `MixtureObjective.score`; key built from `rule_keys` (101-103), which holds antecedent codes, consequent and modifiers only.
- Now: two candidates with the same rules get the same memo entry. `BaseFuzzyRulesClassifier` optimises the partitions unless `linguistic_variables` is given, so the same rule codes over different fuzzy sets are different models, and the second candidate receives the first one's score.
- Change: key the memo on the genotype (REG-20), or add the decoded membership parameters to the key, or install the memo only for fixed partitions (`problem.lvs is not None`).
- Class: method change, in the direction of correctness: scores that were wrong become the candidate's own, so seeded `mixture_search` fits with optimised partitions change. With fixed partitions nothing changes.
- Evidence: measured (`bgpy -B profiles/regression_mixture_memo_check.py 600 8 12 20 [fixed]`, `profiles/regression_mixture_memo_check.txt`): every call re-scored on a deep copy without the memo. Optimised partitions: 240 scores, 178 memo hits, 48 of them returned a score other than the candidate's own (largest difference 0.0041 in macro F1). Fixed partitions: 160 hits, 0 wrong.
- Matters when: `mixture_search=True` without `linguistic_variables`. It also means the memo's measured hit rate (74-79%) overstates what an exact memo can save in that setting: 43-50% of the evaluations repeat a genotype.
- Effort / risk: S; fits get slower where false hits disappear.
- Verify: the check script reports 0 wrong hits; seeded fits with fixed partitions unchanged.

### REG-19: the L-BFGS-B fit itself (numerics-changing options only)
- Where: `rule_mixture.py`:220-239 `RuleMixture.fit`; 389 and 398 `prune_by_mixture`.
- Now: every fit starts from zero weights with `gtol` 1e-6, `ftol` 1e-12 and up to 1,000 iterations; a pruned candidate is fitted twice from scratch; 58-77% of a `mixture_search` fit is inside `minimize`.
- Change, each on its own: (a) start the second fit of `prune_by_mixture` from the surviving rows of the first fit's weights; (b) start a candidate from its parent's weights; (c) a looser tolerance during the search with the present tolerance for the final model; (d) a Newton or IRLS solver (the problem is small: rules x classes unknowns); (e) float32.
- Class: method change for all. The optimum is unique (the penalty makes the loss strictly convex in the weights), but the iterates stop within the tolerance of it, not at it, so weights and occasionally predictions differ. (a) and (c) also break the documented equality between the score a candidate gets in the search and the mixture the final model gets (`prune_by_mixture` docstring), unless the final model is fitted the same way.
- Evidence: measured shares (table above); none of the options was run.
- Matters when: `mixture_search=True`.
- Effort / risk: M; needs a decision on what the search score means.
- Verify: quality against time over seeds.

### REG-20: look the candidate up by genotype before decoding it
- Where: `evolutionary_fit.py`:2813-2816 `_MixtureSearchProblem._evaluate` (another auditor's file; the memo is `rule_mixture.py`:442-444).
- Now: every candidate is first decoded into `RuleSimple`/`RuleBase`/`MasterRuleBase` objects, then its rules are digested and looked up. The decode is 12.3-14.5% of the fit at n=600 by wall clock (17-21% under cProfile) and 3.9% at n=4000, and three candidates in four turn out to be memo hits.
- Change: a `_fitness._FitnessCache` keyed by the chromosome bytes, consulted before `_construct_ruleBase`; the rule-level memo stays behind it. Going further, the digest could be computed from `_array_fitness.decode_rule_arrays` output (object-free) so that phenotype hits skip the object decode too; that key must define the same equivalence as `rule_keys`.
- Class: bit-identical: the same genotype decodes to the same rule base and receives the same value from the existing memo (its entries are never replaced), or the same recomputed value once the memo is full.
- Evidence: measured (`bgpy -B profiles/regression_mixture_memo.py 600 8 12 20` and `... 30 30`, `profiles/regression_mixture_memo.txt`): 50.0% and 42.8% of the evaluations repeat a genotype already evaluated in the fit (the classifier's crossover probability is 0.3); decode 12.3% and 14.5% of the fit. Expected saving: about half of the decode share.
- Matters when: `mixture_search=True` at small n, where the decode is a visible share.
- Effort / risk: S for the genotype memo, M for the object-free key.
- Verify: the fitness sequence of a seeded fit with and without the genotype memo.

### REG-21: `np.unique(firing, axis=0)` when no firing row repeats
- Where: `rule_mixture.py`:204-209 `RuleMixture.fit`.
- Now: the firing rows are sorted as records to merge identical ones (and `firing[:, columns]` copies the matrix first, even when no rule is a duplicate). With crisp cores many rows repeat and the objective gets smaller; with graded memberships none does, and the sort is pure cost: 14.6% of a standalone fit at 2,000 x 30, 35.6% at 20,000 x 30, 56.9% at 20,000 x 30 with mostly 0/1 entries, 16.2% at 20,000 x 100 with 5 classes, all with 100% distinct rows. In `mixture_search` it is 5-10% of the fit.
- Change: (a) rounding-only: skip the merge when a cheap test shows it cannot pay (for example a hash of the rows finds no repeat) and fit on the rows as they are; (b) exact: a faster route to the same sorted unique rows and inverse. For (b), `np.lexsort` plus a neighbour comparison and a hash of the rows plus a sort of the distinct ones both give the same `unique` and `inverse` bytes, but neither is reliably faster.
- Class: (a) rounding-only at the input, and more than that at the output: the rows enter the sums of the objective in another order, L-BFGS-B takes a slightly different path, and the weights agree to the solver tolerance (`gtol` 1e-6), not to the last bit; near-ties in the predictions can flip. (b) bit-identical, no gain confirmed.
- Evidence: measured (`profiles/regression_mixture_profile.txt`, the four `fit` runs): lexsort route against `np.unique`: 12.2 ms vs 12.3, 185.6 vs 140.5 (slower), 82.7 vs 242.2, 190.0 vs 181.0; hash route 19.3, 218.6, 113.8, 206.1 ms (efficiency cores, provisional). Same unique rows and inverse in every case.
- Matters when: mixtures on rule bases whose memberships are graded (triangular partitions, learned partitions) and many samples; `fit_mixture`, `rule_import` surrogates and `mixture_search`.
- Effort / risk: S; (a) changes fitted weights slightly.
- Verify: for (a) compare predictions and the largest weight difference, not bytes.

### REG-22: winning-rule pruning computes the firing twice and scores a model nobody reads
- Where: `rule_mixture.py`:452-466 `MixtureObjective.score` with `pruning='winning_rule'`; `_fitness.py`:441-500 `score_rulebase`.
- Now: `score_rulebase` is called only for its side effect, the pruning ("its score is not used", 453). After pruning it still recomputes the dominance scores of the survivors, the association degrees, the predictions, the macro F1 and the penalties, and returns a value that is dropped. Then `rule_firing` (464) recomputes the firing of the survivors, which `score_rulebase` already holds as `np.ascontiguousarray(firing[:, keep])`.
- Change: a prune-only helper in `_fitness.py` that stops after `purge_rules` and returns the survivors' firing columns; `score` passes them to `RuleMixture.fit`.
- Class: bit-identical if the returned columns are the bytes a fresh `compute_firing_strengths` gives for the pruned rule base (each rule's column does not depend on the other rules; `_fitness.py` already relies on this, "Match the contiguous layout of a fresh reference firing calculation"). Unconfirmed by test.
- Evidence: measured (`profiles/regression_mixture_profile.txt`, third run): `score_rulebase` 9.1% and `rule_firing` 4.4% of the fit at n=600; `compute_firing_strengths` ran 129 times for 55 scored candidates.
- Matters when: `mixture_search=True, mixture_pruning='winning_rule'` (not the default).
- Effort / risk: S.
- Verify: `firing.tobytes()` from the helper against `rule_firing` after pruning, on recorded candidates; seeded fit unchanged.

Nothing found:
- Exact algorithmic: the objective (220-230) is already array code on the merged rows; its temporaries are `(U, K)` and small. `prune_by_mixture` already reuses the firing columns of the survivors for the second fit (397). `remove_rules_at`, `antecedent_keys`, `rule_keys`, the digest and `np.add.at` together are under 1.5% of a `mixture_search` fit.
- Exact caching: the memo exists (see REG-18 for its key); `rule_firing` is computed once per candidate on the default pruning.
- Compiled: nothing; the time is in BLAS products and `exp` inside SciPy's driver. The driver's own Python overhead (12-20% of the fit at these sizes) has no exact replacement.
- Parallel: candidates are independent; `MixtureObjective.cache` and `fits` are the only shared state (dict writes, a counter). Threads are limited by the GIL share of SciPy's driver and the decode; not measured (single thread only in this audit).
- Complexity traps: `RuleMixture.contributions` (262) returns `(samples, rules, classes)` at once, and `rule_import.py`:344 and `BaseFuzzyRulesClassifier.mixture_contributions` pass every row: 8 x n x R x K bytes. `np.unique` sorts n records of R floats.
- Startup: `scipy.optimize` is imported inside `fit` (163), `eval_rules` and `_fitness` inside `score` (437-439); the module itself imports only `hashlib`, `warnings`, `numpy`, `fuzzy_sets` and `rules`. pandas is 79% of its import time and comes from `fuzzy_sets.py`:24 (another auditor's file), not from this one (`profiles/regression_importtime_rule_mixture.txt`).

## ex_fuzzy/centroid.py (209 lines)

Checked: all six categories. Read in full: `center_of_masses`, `compute_centroid_t2_l`, `compute_centroid_t2_r`,
`consequent_centroid_r`, `consequent_centroid_l`, `compute_centroid_iv`, `consequent_centroid`; and the call
sites in `rules.py` (`Rule.consequent_centroid` 705-725, `RuleBaseT2.__init__` 1733-1745 and `inference`
1767-1774, `RuleBaseT1.__init__` 1937-1949).

Hot paths: `RuleBaseT2.inference` calls `consequent_centroid` once per sample in a Python loop (`rules.py`:1770);
each call runs two Karnik-Mendel loops over the rules. `compute_centroid_iv` runs once per consequent term when a
Type-2 rule base with a consequent is built, over a grid of `(hi - lo) / 0.05` points. No estimator of the
library and no benchmark learner reaches this file: classification rule bases are built without a consequent,
and `inference`/`forward` of `RuleBaseT2` have no caller inside `ex_fuzzy` (grep). It matters to users who run
Type-2 fuzzy inference systems directly.

### REG-23: `consequent_centroid_r` / `_l` do not terminate on ordinary rule bases (hang; recorded, not fixed)
- Where: `centroid.py`:109-126 `consequent_centroid_r`, 151-167 `consequent_centroid_l`; reached from `rules.py`:1770-1772.
- Now: the loop stops only when two consecutive estimates are equal as floats (`while yhat != yhat2`), with no iteration limit. The switch index is the last position, in rule order, whose centroid is not above the estimate; the rule centroids are not sorted (several rules share a consequent), and when the selected memberships sum to zero the estimate is set to 0 (121-122, 162-163). The estimates can then cycle for ever.
- Change: at least stop when a switch index repeats without the estimate settling, or cap the iterations. A correct Karnik-Mendel iteration also needs the centroids sorted (with the memberships permuted alike), which changes the values returned for unsorted rule bases.
- Class: method change if the centroids are sorted (other values wherever the rule order is not the centroid order). A cycle check alone leaves every input that terminates today bit-identical and only turns the hang into a result.
- Evidence: measured (`bgpy -B -u profiles/regression_centroid_probe.py 300`, `profiles/regression_centroid_probe.txt`): a `RuleBaseT2` with 12 random rules over quantile partitions; 3 of the first 8 samples did not return within 2 s each; the right-side estimates of the first one repeat with period 3 (0.803, 0.0, 0.668, 0.803, ...). My first profile of `RuleBaseT2.inference` on 4,000 samples was killed at the two-minute limit for this reason.
- Matters when: any call of `RuleBaseT2.inference` or `forward`. In the probe the cycle starts when the switch index reaches the last rule: every weight then comes from the lower firing strengths, they sum to zero for that sample, the estimate is set to 0 and the switch index falls back to the first rule. A sample with no lower firing strength above zero is ordinary for Type-2 trapezoids.
- Effort / risk: S for the cycle check; M to sort and re-test against the brute-force bound of `tests/test_centroids.py`.
- Verify: the probe returns for every sample; `tests/test_centroids.py`.

### REG-24: one Python call of `consequent_centroid` per sample
- Where: `rules.py`:1770-1772 `RuleBaseT2.inference` (another auditor's file) calling `centroid.py`:187-206, 89-126, 129-167.
- Now: for each sample two Python loops of about 3.4 centre-of-mass evaluations each, every evaluation a handful of NumPy calls on arrays of length rules (`np.argwhere` with a `try`/`except`, two slice writes, `np.sum`, a dot product): about 390 us per sample on the efficiency cores with 12 rules, linear in the samples.
- Change: iterate all samples together: estimates as a vector, the switch index per row from one `(samples, rules)` comparison, weights by `np.where(position <= switch, head, tail)`, new estimates as a matrix-vector product over the rows still changing (the script's `batch_side`).
- Class: rounding-only. The per-sample dot product becomes a row of a matrix-vector product, which BLAS sums in another order: 2,588 of 4,000 rows bit-equal, largest difference 2.2e-16. The exact-equality stopping rule can then take one pass more or less, which changes nothing beyond that last bit.
- Evidence: measured (`bgpy -B -u profiles/regression_centroid_fcm.py`, section 1, `profiles/regression_centroid_fcm.txt`), on inputs where the scalar code terminates (sorted centroids, positive lower memberships): loop/batched time = 78 (efficiency cores, provisional); 4 + 4 passes for 4,000 samples.
- Matters when: Type-2 inference on more than a few hundred samples. Only after REG-23.
- Effort / risk: M; the batched form must reproduce the scalar switch rule (last index, zero-mass fallback) or be re-derived with sorted centroids.
- Verify: largest absolute difference against the loop on random inputs; the tests of `tests/test_centroids.py` on single rows.

### REG-25: the switch point of `compute_centroid_t2_l` / `_r` by comparison of the whole grid
- Where: `centroid.py`:45-48 `compute_centroid_t2_l`, 78-81 `compute_centroid_t2_r`; 34 and 67 (`np.mean(memberships, axis=1)` computed once per side); 182-183 `compute_centroid_iv`.
- Now: every iteration compares the whole grid with the estimate (`np.sum(z <= yhat)`), rewrites the whole weight vector from the two membership columns and recomputes the centre of mass: three passes over the grid per iteration, 3 to 4 iterations per side, plus the mean of the memberships twice.
- Change: `k = max(np.searchsorted(z, yhat, side='right') - 1, 0)` (the docstring requires `z` increasing); rewrite only the entries between the previous and the new switch point; compute the mean once in `compute_centroid_iv` and pass a copy to each side.
- Class: bit-identical: the same switch point (measured equal in every iteration at 20, 2,000 and 200,000 grid points), hence the same weights and the same sums.
- Evidence: measured (`profiles/regression_centroid_fcm.txt`, section 2): `center_of_masses`, the part that stays, is 14%, 56% and 13% of `compute_centroid_iv` at 20, 2,000 and 200,000 points (cProfile); the change itself was not timed.
- Matters when: building Type-2 rule bases with a consequent over a wide domain (see REG-26); once per consequent term and rule base, never inside a search.
- Effort / risk: S; `z` must really be sorted, which the callers' `np.arange` grids are.
- Verify: `compute_centroid_iv` bytes old against new on the grids of `tests/test_centroids.py` and on random sorted grids.

### REG-26: the centroid grid length depends on the unit of the consequent (complexity trap)
- Where: `rules.py`:713, 1739, 1943 (`np.arange(domain[0], domain[1], 0.05)`, another auditor's file), feeding `centroid.py`:170-184 and 9-20.
- Now: the number of grid points is `(hi - lo) / 0.05`: 33 points for a consequent on [0.04, 1.68] (the probe's), 20 on [0, 1], and 10^6 for a target measured in tens of thousands, evaluated per consequent term at every construction of a `RuleBaseT1`/`RuleBaseT2` with a consequent and per `Rule.consequent_centroid`. Time and memory scale with the unit, and the accuracy of the centroid falls with it.
- Change: a fixed number of points per domain (`np.linspace(lo, hi, m)`).
- Class: method change: other grid, other centroids.
- Evidence: code reading; the grid lengths are printed by `profiles/regression_centroid_probe.py`.
- Matters when: regression-style consequents in natural units.
- Effort / risk: S; changes the consequent centroids of existing models.
- Verify: centroid values against a fine grid for triangular and trapezoidal sets.

Nothing found:
- Exact caching: `Rule.consequent_centroid` already memoises its result (`rules.py`:709-711); the rule-base constructors compute each consequent term once and index it per rule.
- Compiled: the Karnik-Mendel loops are the textbook case for a compiled kernel, but the batched NumPy form of REG-24 removes the per-sample Python loop; nothing is left that needs one.
- Parallel: nothing; the work is a few passes over small arrays.
- Numerics-changing: REG-24 (rounding) and REG-26 (grid); an enhanced Karnik-Mendel or a closed-form type reduction (Nie-Tan) would be a method change and is not proposed.
- Startup: the module imports NumPy only (`profiles/regression_importtime_centroid.txt`).

## ex_fuzzy/cognitive_maps.py (238 lines)

Checked: all six categories. Read in full: `_threshold_modules`, `_look_attractors`, `_look_periods`,
`look_pattern_states`, `study_attractors_FCM`, `attractors_report`, and every method of `FuzzyCognitiveMap`.

Hot paths: `FuzzyCognitiveMap.step` (189): one vector-matrix product, one threshold, and the formatting of the
state. `simulate` and `look_pattern_states` call it in Python loops; `study_attractors_FCM` runs
`random_inits x (max_steps + 50)` steps. Nothing else in the library uses this module (grep: tests only).

### REG-27: every step converts the connections and builds a `pd.Series` that the loops discard
- Where: `cognitive_maps.py`:189-193 `step`, 180-186 `_format_state`, 172-177 `var_names`, 203-204 `simulate`, 90-93 `look_pattern_states`.
- Now: with DataFrame connections each step converts the frame with `np.asarray`, lists its columns and builds a `pd.Series`; `simulate` and the burn-in of `look_pattern_states` throw the Series away, and the recording loop converts it back with `np.asarray`.
- Change: a private `_advance()` that works on `np.asarray(self.connections)` taken once per `simulate` / `look_pattern_states` call and stores the new state without formatting; `step()` stays `_advance()` plus `_format_state()`; `simulate` formats once at the end.
- Class: bit-identical: the same product and threshold on the same arrays; only discarded objects are no longer built. Measured: the same final state after 3,000 steps.
- Evidence: measured (`bgpy -B -u profiles/regression_centroid_fcm.py`, section 3, `profiles/regression_centroid_fcm.txt`): with DataFrame connections `_format_state` is 54% (8 concepts) and 61% (60 concepts) of `simulate(3000)` and the rest of `step`, mostly the conversion, 43% and 35% (cProfile); library/plain-array loop time = 36.4 and 34.1 (efficiency cores, provisional). With ndarray connections the ratio is 1.0 and 0.9: nothing to gain there.
- Matters when: maps given as DataFrames (the documented way to name the concepts), long simulations, `study_attractors_FCM`.
- Effort / risk: S; the connections may be reassigned between calls (`add`), so convert per call, not per object.
- Verify: `simulate`, `look_pattern_states` and `study_attractors_FCM` outputs equal on seeded runs; `tests/test_cognitive_maps.py`.

### REG-28: `study_attractors_FCM` simulates the initial states one at a time
- Where: `cognitive_maps.py`:114-118 `study_attractors_FCM`, 90-93 `look_pattern_states`.
- Now: `random_inits` independent trajectories, each `max_steps + 50` Python-level steps.
- Change: draw the initial states as one `(random_inits, concepts)` array and advance them together with one matrix product per step; detect the patterns per row afterwards.
- Class: bit-identical on this machine by test, rounding-only in general. The draws are the same (`np.random.randint(0, 2, (inits, concepts))` equals the per-init calls, measured), and the batched product equalled the per-state product for 200/200 states of 60 concepts; but it is another BLAS routine, and a product that lands within an ulp of the threshold could be cut differently.
- Evidence: measured identity (`profiles/regression_centroid_fcm.txt`, last two lines); the time was not measured. After REG-27 a step on arrays is a few NumPy calls, so batching divides the Python overhead by `random_inits` (10 by default).
- Matters when: attractor studies with many initial states.
- Effort / risk: M; `look_pattern_states` takes one map with one state, so the batched loop needs its own helper.
- Verify: the attractor dictionary equal to the present one for seeded runs on several maps, including weights that sum close to the threshold.

### REG-29: pandas is imported for one optional `pd.Series`
- Where: `cognitive_maps.py`:28 (`import pandas as pd`), used at 186 and in annotations (which `from __future__ import annotations` already keeps unevaluated).
- Now: `import ex_fuzzy.cognitive_maps` is 96% pandas import time; the module needs pandas only when the connections are a DataFrame, in which case the caller has imported it already.
- Change: import pandas inside `_format_state` when the map has variable names.
- Class: bit-identical.
- Evidence: measured (`bgpy -B -X importtime -c "import ex_fuzzy.cognitive_maps"`, `profiles/regression_importtime_cognitive_maps.txt`).
- Matters when: the module is used on its own with NumPy matrices; any other Ex-Fuzzy module imports pandas through `fuzzy_sets.py` anyway.
- Effort / risk: S.
- Verify: `-X importtime` lists no pandas; `tests/test_cognitive_maps.py`.

Nothing found:
- Exact algorithmic, beyond REG-27: `_look_periods` (70-72) compares states pairwise in Python but stops at the first mismatch of each candidate period, at most a few dozen `np.array_equal` calls on 50 recorded states; `_look_attractors` 49 calls; `attractors_report` builds a few strings. All negligible next to the simulation.
- Exact caching: `_threshold_modules` evaluates `np.abs` and `np.sign` once per step; nothing is computed twice.
- Compiled: nothing; a step is one BLAS product.
- Parallel: trajectories are independent, but each is a chain of tiny steps; batching (REG-28) is the useful form.
- Numerics-changing: none proposed.
- Complexity traps: none; memory is the 50 recorded states.

# deep_mine

Status: complete (2026-12-14). All six files were read in full and each has a section. 26 findings: DEEP-01 to
DEEP-11 (`ferl_deep.py`) and MINE-01 to MINE-15 (the other five files; MINE-15 sits with `_fuzzy_association.py`).
By class, counting a finding by its main change: 23 bit-identical, 1 rounding-only (MINE-05), 2 method change
(MINE-09, DEEP-10); MINE-04, MINE-08 (d), MINE-10 (b), MINE-11 and DEEP-05 (d) have a rounding-only or method-change
variant, stated in their Class line. Every finding states whether it was measured or is code reading only.

All times come from `speedup/bgpy` (efficiency cores, shared, load
average 10-15 during the runs): only shares and ratios are usable, and every ratio below is "efficiency cores,
provisional". Scripts, all in `speedup/profiles/`:
`deep_mine_frc_stages.py` (stage shares of a Mine+Search fit), `deep_mine_select_micro.py` (one generation of
`select_rules` and exact alternatives), `deep_mine_frc_parts.py` (mutual information, mining, prescreen, scores),
`deep_mine_deepferl.py` (DeepFERL shares, tree statistics, exact variants B-E), `deep_mine_rulemine.py`
(`RuleMineClassifier`), `deep_mine_evidence.py` (evidence combination), `deep_mine_reduceat_order.py` (the order of
`np.add.reduceat`). Where a finding says an alternative was measured identical, it is implemented in one of these
and compared with the library's result with `np.array_equal`; findings marked "code reading only" were not run.

## Measured stage shares of a default Mine+Search fit (additive, benchmark default configuration)

Command: `bgpy profiles/deep_mine_frc_stages.py <task> additive 100 <max_rows>`. The large tasks are row subsamples
of the grid's fit split (a full fit does not finish in two minutes on the efficiency cores).

| Task (rows used x columns, classes) | Pool (per class) | Generations | select_rules | of which `_population_predictions` | Mutual information | Mining | Prescreen | Masks already scored | Distinct association rows |
|---|---|---|---|---|---|---|---|---|---|
| anneal (479 x 31, 5) | 189 (50,46,50,2,41) | 100 | 88.9% | 86.3% | 6.1% | 3.9% | 0.8% | 11.9% | 143 of 479 |
| MIC (905 x 128, 8) | 228 (6,46,50,1,38,32,5,50) | 100 | 68.0% | 66.3% | 26.4% | 4.9% | 0.3% | 4.5% | 92 of 905 |
| heloc (5577 x 23, 2) | 22 (13,9) | 34 | 70.4% | 66.3% | 17.2% | 4.4% | 6.9% | 49.3% | 2787 of 5577 |
| SDSS17 (8000 of 41628 x 11, 3) | 133 (50,50,33) | 87 | 86.5% | 83.6% | 5.3% | 4.7% | 3.2% | 27.6% | 7751 of 8000 |
| customer_satisfaction (4000 of 69269 x 22, 2) | 100 (50,50) | 66 | 86.6% | 83.1% | 4.4% | 3.5% | 5.1% | 22.0% | 1295 of 4000 |
| APSFailure (4000 of 40533 x 338, 2) | 54 (50,4) | 38 | 39.8% | 37.4% | 52.2% | 3.0% | 4.6% | 28.2% | 2553 of 4000 |
| GiveMeSomeCredit (4000 of 80000 x 12, 2) | 16 (14,2) | 28 | 55.7% | 50.0% | 23.6% | 10.0% | 9.0% | 55.9% | 1950 of 4000 |
| Diabetes130US (4000 of 38142 x 43, 2) | 7 (6,1) | 22 | 33.1% | 28.4% | 49.3% | 11.9% | 3.5% | 93.8% | 199 of 4000 |

Everything else (`construct_partitions`, `membership_matrices`, `_build_rule_base`, `_scores`, `fit_belief_weights`)
is under 1% each on every task.

One 20,000-row synthetic check (`DM_NGEN=2 DM_P=12 DM_REPEAT=1 DM_DENSITIES=0.3 DM_BUDGETS=4e6,2e5 bgpy
profiles/deep_mine_select_micro.py synth:20000:12:3`, 12 continuous features, 3 classes, pool 77): mutual
information 16.5 s, mining 6.0 s, prescreen 1.3 s, and 0.99 s per generation of `select_rules`. At 100 generations
that is about 80% selection, 13% mutual information, 5% mining.

### What the grid record's default fits are made of

The cost of a fit is `MI + mining + prescreen + generations x 60 x n x pool`. The terms that differ between tasks:

- **Pool size** (the `N` of `select_rules`): at most `candidates_per_class` (50) per class, but `prescreen` stops a
  class as soon as every sample of the class is covered twice or no rule adds weighted relative accuracy, and a
  class whose rules fail `min_confidence=0.5` only gets the 5 fallback rules of `best_rules_for_class`. Balanced or
  easy tasks fill the pool (SDSS17 133, customer_satisfaction 100); skewed tasks do not (GiveMeSomeCredit 16,
  Diabetes130US 7, APSFailure 54 with 4 for the minority class).
- **Generations**: stops after `patience=20` without improvement. A small pool converges in 22-38 generations, a
  full one runs 66-100.
- **Terms per feature**: 3 for binary tasks, 5 otherwise, so mining enumerates 1,788 rules per mined feature set of 8
  for binary tasks and 7,740 for others (`C(8,1)T + C(8,2)T^2 + C(8,3)T^3`), once per class when features are capped.
- **Mutual information**: only when the task has more columns than `max_features_`; once per class; cost grows with
  rows x columns and is paid for every column, not only the 8 kept.

Reading the grid's five numbers with the shares above:

- SDSS17, 79 s (41,628 x 11, 3 classes): selection. Full pool (about 133-150 rules), 87-100 generations, each one
  `60 x 41,628 x 133` products followed by `60 x 41,628 x 3` `reduceat` segments. 86.5% measured on the subsample.
- customer_satisfaction, 75 s (69,269 x 21): selection. Full pool of 100 and 66 generations at 69,269 rows. 86.6%
  measured on the subsample. Most columns are whole-numbered ratings, so its association matrix has only 32%
  distinct rows (MINE-03).
- APSFailure, 49 s (40,533 x 170, 338 columns after preparation): mutual information first (52% on the subsample:
  two passes over 338 columns), selection second (40%: pool 54, 38 generations).
- GiveMeSomeCredit, 17 s (80,000 x 10, 12 columns): the minority class passes no threshold, so the pool is 16 rules
  and the search stops after 28 generations; selection 56%, mutual information 24%, mining 10%, prescreen 9%. It is
  4x cheaper than SDSS17 despite twice the rows because `pool x generations` is about 25x smaller.
- Diabetes130US, 7 s (38,142 x 47): pool of 7, 22 generations; half of the fit is mutual information (49%), a third
  is selection, and 94% of the masks the search scores were already scored (only 128 masks exist).

### Outside the default configuration

The shares above are for the default configuration only. The benchmark's search space (`benchmark_tabarena.py`,
`frc`) moves each stage differently (code reading, except the one run below):

- `max_features` 4-16: mining enumerates `sum_k C(f, k) T^k` rules per mined feature set: 1,788 (3 terms) or 7,740
  (5 terms) at 8 features and 3 conditions, 16,248 or 73,080 at 16 features, about 9 times more. Mutual information
  does not depend on it (every column is scored whenever the task has more columns than the cap).
- `nAnts` 1-4: 4 switches `mine_candidates` to the pruned search and adds `C(f, 4) T^4` rules before pruning
  (147,420 at 16 features and 3 terms); see MINE-15 for its memory.
- `n_linguistic_variables` 2-5: the `T` above.
- `min_support` 0.01-0.2 and `min_confidence` 0.3-0.9: how many candidates survive, how hard the pruned search
  prunes, and whether a minority class gets a full pool or the 5 fallback rules.
- `candidates_per_class` 20-200: the pool of `select_rules` up to 200 per class, so up to 4 times the default cost
  per generation, when prescreen's covering does not stop earlier.
- `rule_penalty`: how fast masks thin out and when the search stops.

One run at the wide end (`DM_CONFIG="{'nAnts': 4, 'max_features': 16, 'candidates_per_class': 200}" bgpy
profiles/deep_mine_frc_stages.py heloc additive 30 1500`, 1,500 rows): mining 75.1% of the fit, selection 14.0% (30
generations; the pool stayed at 23 rules because the covering stopped), mutual information 8.5%, prescreen 1.3%. So
for such configurations the mining findings (MINE-06, MINE-15) come before the selection ones, and MINE-06 (a) alone
would remove about 37% of that fit on a binary task.

## ex_fuzzy/_fuzzy_association.py (471 lines)
Checked: all six categories. Read in full: `membership_matrices`, `rule_firing`, `_empty_pool`, `_concat`, `_take`,
`_merge`, `_combinations`, `_row_keys`, `mine_candidates` (exhaustive and Apriori paths), `best_rules_for_class`,
`prescreen`, `class_scores`, `predict_from_scores`, `_population_predictions`, `select_rules`.
Hot paths: per generation `select_rules.evaluate` builds a `(P, n, N)` float array (individuals x samples x pool
rules) and reduces it with `P x n x K` `reduceat` segments; per mined feature tuple `mine_candidates.score` builds
`T^depth x n` firing; per prescreen pick two matrix-vector products over `500 x n`.

### MINE-01: score an individual from its selected rules only, in rule-major layout (both rule modes)
- Where: `_fuzzy_association.py`:361-374 `_population_predictions`, called from :422-433 `select_rules.evaluate`
- Now: `selected = masks[:, None, :] * association[None, :, :]` multiplies every individual by the whole pool over
  all samples (`P x n x N` products into a temporary of up to 256 MB, `MEMORY_BUDGET`), then `np.add.reduceat` /
  `np.maximum.reduceat` calls one inner loop per (individual, sample, class) segment: `P x n x K` calls on runs of at
  most 50 values. `association` is `(firing * weight).T`, a transposed view, so axis 2 is not even contiguous.
  Measured split of one chunk: `reduceat` 47-71%, the product 10-30%, `scores.max(2) <= 0` 2-14%, `argmax` 1-5%,
  the class counts 0-5%.
- Change: keep `assoc_T = firing * weight[:, None]` as it is built, `(N, n)` C-contiguous, and loop over the
  individuals of a generation (60) and the class runs, touching only the selected rows:
  - `rule_mode="sufficient"`: `scores[c] = assoc_T[cols].max(0)` with `cols` the selected rows of the class run, 0
    where none is selected (and `max(.., 0)` if a weight could be negative, i.e. `tolerance < 0`, because an
    unselected rule contributes `0 x a`); then `scores.argmax(0)` over a `(K, n)` array and the same `<= 0` default.
  - `rule_mode="additive"`: reproduce `reduceat`'s order exactly. For a run `[s, e)` NumPy computes
    `a[s] + pairwise(a[s+1:e])`, and `pairwise` over `m = e - s - 1` values is: `m < 8`: left to right; `8 <= m <=
    128`: eight accumulators `r[j] = a[j] + a[j+8] + a[j+16] ...` over the first `m - m % 8` values, combined as
    `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))`, then the last `m % 8` values added left to right; `m > 128`: split at
    `m // 2` rounded down to a multiple of 8 and add the two halves. An unselected rule contributes exactly `+0.0`,
    and `x + 0.0 == x`, so skipping it inside this fixed bracketing gives the same float; skipping it and summing the
    remaining columns in any other bracketing does not (measured: `association[:, cols].sum(1)` differs from
    `reduceat` in 3.1-3.6% of the scores). The implementation is one helper that walks the run's positions in that
    bracketing and adds the selected rows (`_pairwise` / `predict_additive_lanes` in the script).
- Class: bit-identical. Sufficient: a maximum over the same values. Additive: the same additions in the same order
  with zeros left out; verified bit for bit on the scores (`np.array_equal(reduceat, emulation)` is True on splice,
  heloc and the 20,000-row synthetic pool) and on predictions and fitness for 60 individuals at three densities. Real pools have runs of at most 50 rules, so
  every branch was also checked on random data with runs of 1 to 400 rules (`bgpy
  profiles/deep_mine_reduceat_order.py`: bit-identical on all, including the split above 128 that
  `candidates_per_class` up to 200 in the benchmark's search space reaches).
  The additive order is NumPy's implementation of `DOUBLE_pairwise_sum` as reached from `reduceat` (NumPy 2.5.5
  here); it is not documented API, so the implementation needs a one-off self-check against `np.add.reduceat` on
  random data at import or in the tests, as `SPEED_UP.md` "NumPy's summation order is version dependent" does for
  `_StreamingSum`.
- Evidence: measured (`bgpy profiles/deep_mine_select_micro.py splice`, `... heloc`, and the 20,000-row run).
  `_population_predictions` is 28-86% of a fit (table above). Per generation against the library's code, identical
  results: splice (1701 x 120 pool) additive x5.3 at the initial population's density, x9.7 at 30% selected, x10.5
  at 10%; sufficient x4.0, x8.7, x10.8; heloc (5577 x 22) additive x8.6, sufficient x6.8 at 30%; synthetic 20,000 x
  77 additive x3.3, sufficient x4.0 at 30% (efficiency cores, provisional). On anneal (479 x 189 pool, 5
  classes, the smallest shape timed) additive x2.9, x2.8, x10.4 and sufficient x4.8, x4.1, x6.8 at the three
  densities, so the per-individual loop does not lose at small n. Over the eight fits of the table masks hold
  24-69% of the pool on average and 10-67% in the last generation (24-45% and 10-34% without Diabetes130US, whose
  pool has 7 rules).
- Matters when: every Mine+Search fit (exfuzzy-frc-additive and exfuzzy-frc-sufficient); most on SDSS17,
  customer_satisfaction, APSFailure, kddcup09 where a default fit takes 23-79 s.
- Effort / risk: M; the additive order must be pinned by a test against `np.add.reduceat`; the per-individual
  Python loop costs about `selected + 8K` vector operations per individual, measured faster down to n = 479 and not
  timed below that.
- Verify: for recorded populations of a real fit, compare `prediction` arrays and fitness vectors with the current
  `_population_predictions`; then whole fits (`rule_base_`, `predict_proba`) on the existing
  `tests/test_fuzzy_association.py` / `tests/test_fuzzy_rules_classifier.py` cases. Time `select_rules` per
  generation.

### MINE-02: remember the fitness of every mask already scored
- Where: `_fuzzy_association.py`:422-433 `evaluate`, :447 and :458 its two callers
- Now: every child is scored, although the fitness is a pure function of the mask. The initial population is two
  thirds all-ones masks when no rule cap is set (`densities` = 0.5, 1.0, 1.0 at :442, so about 39 of 60 individuals
  are identical), and uniform crossover of similar parents with mutation rate `1/N` returns a parent unchanged with
  probability about 0.37.
- Change: a dict from `mask.tobytes()` to the unpenalised macro F1 (or to the full fitness), consulted before
  scoring; score only the distinct unseen masks of a generation and scatter the results. No generator call moves.
- Class: bit-identical. The same function value for the same mask; the population, the stable sort and the random
  stream are untouched.
- Evidence: measured (`bgpy profiles/deep_mine_frc_stages.py <task> additive`): masks already scored earlier in the
  same fit: MIC 4.5%, anneal 11.9%, customer_satisfaction 22.0%, SDSS17 27.6%, APSFailure 28.2%, heloc 49.3%,
  GiveMeSomeCredit 55.9%, Diabetes130US 93.8%. The saving is that share of `_population_predictions`.
- Matters when: small pools (binary skewed tasks) most; all Mine+Search fits.
- Effort / risk: S; memory is one float per distinct mask (at most 6,060 masks of N bytes per fit).
- Verify: same `population[argmax]` and fitness trajectory as the current code for fixed seeds; count evaluations.

### MINE-03: score each distinct association row once, with counts
- Where: `_fuzzy_association.py`:399-433 `select_rules` (`association`, `members`, `evaluate`)
- Now: every sample is scored for every individual. Two samples with the same row of `association` always get the
  same prediction, and samples no pool rule fires on always get the default class.
- Change: once per fit, `rows, inverse, counts = np.unique(association, axis=0, ...)` (or a hash of the row bytes),
  then count the pairs (distinct row, class); score the distinct rows only and build `predicted` and
  `true_positive` as weighted integer counts (`np.bincount(..., weights=pair_counts)`), which feed `_macro_f1`
  unchanged. Skip when fewer than, say, 10% of the rows repeat.
- Class: bit-identical. Scores are computed per row with the same operations; the counts are integers.
- Evidence: measured: distinct rows are 10% of the samples on MIC, 30% on anneal, 32% on customer_satisfaction, 5%
  on Diabetes130US, 49-50% on heloc and GiveMeSomeCredit, 64% on APSFailure, 79% on splice, 87-97% on continuous
  data (synthetic, SDSS17). The grouped evaluation reproduced predictions and fitness exactly
  (`deep_mine_select_micro.py`, last lines). `np.unique(axis=0)` took 0.55 s for 20,000 x 77 against 0.99 s for one
  generation there, so it pays for itself within a generation or two when rows repeat. Samples that fire no pool
  rule are 0-10% of the rows; they collapse into one row here, so they need no separate treatment.
- Matters when: tasks with categorical or whole-numbered columns (customer_satisfaction, the second most expensive
  Mine+Search fit of the grid).
- Effort / risk: S-M; the row sort costs `n log n x N` comparisons, so decide from a cheap hash first.
- Verify: fitness vectors equal to the ungrouped evaluation for recorded populations.

### MINE-04: compiled kernel for the population score over the non-zero firing
- Where: `_fuzzy_association.py`:361-374 and :422-433
- Now: dense `P x n x N` work, although the pool's weighted firing is sparse: non-zero share 2.5% (MIC), 7-9%
  (anneal, splice, customer_satisfaction, synthetic), 11% (SDSS17), 18-20% (heloc, Diabetes130US), 38-45% on the
  tiny pools.
- Change: store the pool's firing by sample in CSR form (columns sorted) and write a Cython kernel in the style of
  `ex_fuzzy/_ferl_kernels.pyx`: for each individual and sample walk the sample's non-zeros, skip unselected rules,
  accumulate per class (maximum, or the eight accumulators of MINE-01 keyed by the rule's position in its run),
  take the arg-max and increment the confusion counts directly. Cost `P x nnz` instead of `P x n x N`, no
  temporaries. The loop over individuals has no shared state and can release the GIL (`prange`).
- Class: bit-identical if the additive branch keeps the bracketing of MINE-01; rounding-only if it sums left to
  right.
- Evidence: measured sparsity above; the kernel itself is not built (code reading only for the gain).
- Matters when: after MINE-01 to MINE-03 the selection is still the largest stage on SDSS17-sized tasks.
- Effort / risk: M-L; a compiled extension with a NumPy fallback, as the FERL kernels.
- Verify: predictions and fitness against the NumPy path on recorded populations.

### MINE-05 (numerics-changing): class scores by one matrix product per class
- Where: `_fuzzy_association.py`:365-369
- Now: `np.add.reduceat` in NumPy's pairwise order.
- Change: `scores[:, :, c] = masks[:, s:e] @ assoc_T[s:e]` per class run (BLAS `dgemm`).
- Class: rounding-only. BLAS sums in another order, so a near-tie between two classes can flip a prediction and
  with it a fitness value and the search. In the samples measured no prediction changed (0 of 102,060 on splice, 0
  of 111,540 on heloc, 0 of 240,000 on the synthetic pool), which is not a guarantee.
- Evidence: measured: x11-17 on splice, x5.9 on heloc, x4.5 on the 20,000-row pool per generation, on one thread
  (efficiency cores, provisional). Not better than MINE-01 at low mask density, and MINE-01 is exact.
- Matters when: only if MINE-01 is rejected; additive mode only.
- Effort / risk: S; changes results silently on ties, and thread count then affects reproducibility.
- Verify: not identity; compare final models over seeds.

### MINE-06: mining re-runs identical work per class when features are capped
- Where: `classifiers.py`:475-494 `_mine_per_class`; `_fuzzy_association.py`:117-249 `mine_candidates`
- Now: with `feature_selection='per_class'` and more columns than `max_features_`, `mine_candidates` runs once per
  class over that class's features, enumerates and scores the rules of every class (`by_class = firing @ onehot`,
  blocks, trimming, final `_concat` / `_take` copies of `firing` for all classes, fallbacks for classes that stored
  nothing) and `_mine_per_class` then keeps only the rows whose consequent is the class. For two classes the two
  feature sets are normally the same (the two one-vs-rest label vectors are complements), so the second call
  repeats the first exactly.
- Change: (a) memoise `mine_candidates` on the tuple of the class's features within `_mine_per_class`; (b) give
  `mine_candidates` an `only_class` argument that skips storing, trimming, the final `_concat`/`_take` and the
  fallback of the other classes (the statistics still need all classes); (c) in `_combinations` (:96-108) keep the
  product of a feature pair `(a, b)` and reuse it for every triple `(a, b, c)` instead of rebuilding it per triple.
- Class: bit-identical. (a) same inputs, same call (measured: the two calls of a binary fit return equal pools,
  firing included); (b) the kept class's blocks are built by the same operations in the same order; (c) the same
  product `(a * b) * c` (measured equal).
- Evidence: measured (`bgpy profiles/deep_mine_frc_parts.py heloc`, `... Diabetes130US 4000`, `... SDSS17 8000`,
  `... MIC`): mining is 3-12% of a fit. Binary tasks: one distinct feature set of two, so (a) removes 50% of the
  rule rows enumerated. More classes share little: 8 distinct sets of 8 on MIC (4% fewer rows if every distinct
  feature tuple were mined once), 3 of 3 on SDSS17. Inside one call: the products are 15-41%, `firing.sum(1)`
  4-10%, `firing @ onehot` 6-35%, and thresholds, storing, trimming and concatenating 14-75% (largest on small n),
  which bounds (b). For (c) the pair products are 17-31% of the depth-3 multiplications, so about 3-10% of mining.
- Matters when: binary tasks with more than 8 columns (most of the grid): (a) halves mining. That is 2-6% of a
  default fit, but mining is 75% of the fit at the wide end of the benchmark's search space (measured on 1,500 rows
  of heloc with `nAnts=4`, `max_features=16`, `candidates_per_class=200`, see "Outside the default configuration").
- Effort / risk: S.
- Verify: `candidates` pools equal field by field (`np.array_equal` on firing).
- Refuted while measuring: mining with statistics only and rebuilding the survivors' firing with `rule_firing` at
  the end gives the identical pool and identical prescreen output but is not faster (x0.39-1.12): the copies it
  avoids cost no more than the per-rule Python loop it adds. Not proposed.

### MINE-07: prescreen copies the class's columns of the firing matrix at every pick
- Where: `_fuzzy_association.py`:315-329 `prescreen`
- Now: each of up to `per_class` (50) picks evaluates `F[:, positives] @ weights[positives]`, a fresh
  `rows x n_class` copy (up to 500 x n) per pick, although `F` and `positives` do not change; only `weights` does.
- Change: build `F_pos = F[:, positives]` once per class before the loop and reuse it; keep `weights_pos` as its own
  vector and write it back.
- Class: bit-identical. The same array contents and layout go into the same BLAS call (the copy is not
  C-contiguous, so it must be the same expression, not a re-laid-out one).
- Evidence: measured (`bgpy profiles/deep_mine_frc_parts.py <task>`, a copy of the function with timers): the
  per-pick copy is 68-70% of prescreen on heloc, 55% on SDSS17 (8,000 rows), 54% on Diabetes130US, 26% on MIC; with
  the copy hoisted the same rows are chosen and prescreen runs x2.3-2.7 on heloc, x2.4 on SDSS17, x1.9 on
  Diabetes130US, x1.3 on MIC (efficiency cores, provisional). Prescreen is 3-9% of a fit on the larger tasks.
- Matters when: large n.
- Effort / risk: S; memory of one extra `rows x n_class` array per class (already allocated transiently today).
- Verify: same `chosen_rows`.

### MINE-15: the pruned (Apriori) search keeps the firing of every extendable rule of a level
- Where: `_fuzzy_association.py`:197-239 `mine_candidates` (`prune=True`, which `nAnts >= 4` selects), the store at
  :238 and the sibling test at :228
- Now: after scoring a feature tuple, `current[feature_tuple] = (survivors, firing[extendable], keys)` keeps the firing
  of every rule that may still be extended, for every tuple of the level, until the next level is built. That is
  `extendable rules x n` doubles, bounded by neither `MEMORY_BUDGET` nor `per_class_cap` (both bound the kept
  candidates only): the samples x rules trap of this module. With 16 features there are 560 feature triples, up to
  15,120 (3 terms) or 70,000 (5 terms) depth-3 rules; if a third of them stay extendable at `min_support=0.01`,
  that is 1.6 or 7.5 GB at 40,000 rows, once per class. Tuples that end in the last feature are stored although
  nothing can extend them. Line 228 runs `np.isin` once per dropped position per tuple on keys that are small
  integers.
- Change: (a) do not store firing for a tuple whose last feature is the last one; (b) keep only the surviving term
  rows and rebuild a parent's firing from the memberships when its children are formed (the same left-to-right
  product, so one multiplication per earlier condition more), or store firing only while a budget lasts and rebuild
  beyond it; (c) replace `np.isin` by a boolean table indexed by the key.
- Class: bit-identical: storage and lookup only; the products are formed in the same order, which the training
  scores check of `deep_mine_frc_parts.py` confirms for `rule_firing` against mined firing.
- Evidence: code reading only for the memory (how many rules stay extendable was not measured). Measured: with
  `nAnts=4` and 16 features mining is 75% of a fit ("Outside the default configuration", above).
- Matters when: the benchmark's search space draws `nAnts` from 1 to 4, `max_features` up to 16 and `min_support`
  down to 0.01; on the large tasks such a configuration is a candidate for the grid's longest fits (159 s and 187 s
  per configuration against 79 s for the worst default), which was not verified.
- Effort / risk: S for (a), (c); M for (b).
- Verify: equal `candidates` pools with `prune=True`; peak memory with `tracemalloc` on a 4-condition search.

Nothing found:
- Chunk size / memory budget of `evaluate` (:407, :424): measured, no consistent gain from smaller chunks: x0.6-1.5
  on splice, heloc and the 20,000-row pool, x0.8-2.1 on anneal (best with one individual per chunk). The cost is
  `reduceat`'s call per segment, not memory traffic. The `(P, n, N)` temporary is the module's
  samples x rules x population array; `MEMORY_BUDGET` caps it at 256 MB and MINE-01 removes it.
- Counting `predicted` / `true_positive` with one `bincount` instead of a pass per class (:428-430): measured, the
  counting is 0-5% of a generation and `bincount` is not reliably faster (x0.64-1.04 on small n, x1.7-6.9 at 20,000
  rows): not worth a finding. The lead is refuted as a priority.
- Samples that fire no pool rule: 0-10% of the rows; covered by MINE-03, no separate treatment needed.
- Parallel: the individuals of a generation, the feature tuples of `mine_candidates` and the classes of `prescreen`
  are independent and their NumPy loops release the GIL, so threads would work without pickling anything; whether
  that helps depends on the cores the benchmark gives a learner (not checked), and MINE-01 to MINE-03 come first.
  Not listed as a finding.
- Numerics-changing, beyond MINE-05: float32 firing (halves the memory traffic of mining and scoring, changes
  near-ties); a compiled miner over the non-zero memberships only (the depth-3 firing is 2-16% non-zero) would
  change the row sums' order, and `mine_candidates`' docstring already keeps the exhaustive path for that reason;
  scoring early generations on a row subsample is a method change. Listed, not proposed.
- Prediction (`rule_firing` :51-59, `class_scores` :336-351): a product per condition and a reduction per class
  over at most a few dozen rules; under 0.1% of a fit. Nothing to gain.
- Startup: the module imports only NumPy, `itertools`, `time` and `_fitness`.

## ex_fuzzy/classifiers.py (764 lines, CRLF)
Checked: all six categories. Read in full: `RuleMineClassifier`, `FuzzyRulesClassifier` (all methods),
`RuleFineTuneClassifier`.
Hot paths: `FuzzyRulesClassifier.fit` is a pipeline of `_feature_scores` (once per class), `construct_partitions`,
`membership_matrices`, mining (once per class when capped), `prescreen`, `select_rules`, `_scores` and
`fit_belief_weights`; prediction is `membership_matrices` + `rule_firing` + `class_scores`.

### MINE-08: mutual information is computed once per class over every column
- Where: `classifiers.py`:336-345 `_feature_scores`, :410-416 `fit`
- Now: `mutual_info_classif(X, y == c)` for each class, on all columns; each call re-detects the categorical columns
  (`utils.detect_categorical_mask`, a pandas pass per column), re-validates and re-scales `X`, and for each
  continuous column builds a k-d tree and two nearest-neighbour searches.
- Change: (a) hoist `detect_categorical_mask(X)` out of the per-class loop (it depends on `X` only); (b) for two
  classes compute the scores once and use them for both classes: `y == 0` and `y == 1` are complementary labelings
  of the same partition of the samples; (c) pass `n_jobs` (the installed scikit-learn 1.9.1 has the parameter and
  computes the columns in parallel) or run the classes in threads; (d) numerics-changing options: score on a row
  subsample, or use `f_classif`.
- Class: (a) bit-identical. (b) bit-identical as measured: with the same `random_state`,
  `mutual_info_classif(X, y == 0)` and `mutual_info_classif(X, y == 1)` returned the same bits for every column on
  heloc (23 continuous columns) and on 4,000 rows of Diabetes130US (24 discrete and 19 continuous columns), and the
  same 8 features are kept. For continuous columns this holds by construction (the estimator computes one radius
  and three counts per sample, and the label's name only chooses which mask fills them; the noise added to `X` is
  the same draw). For discrete columns the same contingency terms are summed in a permuted order, so equality is
  measured (24 columns), not guaranteed: to be unconditionally exact, reuse the continuous columns and recompute
  the discrete ones, which are the cheap part. (c) bit-identical (columns are scored independently after the
  noise is drawn). (d) method change.
- Evidence: measured share: 4-6% on SDSS17, customer_satisfaction and anneal, 17% heloc, 24% GiveMeSomeCredit, 26%
  MIC, 49% Diabetes130US, 52% APSFailure; 16.5 s of a 20,000 x 12, 3-class fit before any generation runs.
  `detect_categorical_mask` is 1.1-2.2% of a `_feature_scores` call on continuous data and 8.3% on MIC (106 discrete
  columns of 128) (`bgpy profiles/deep_mine_frc_parts.py <task>`). (b) halves the stage on every binary task with
  more than 8 columns, which is most of the grid, including three of the four tasks where this stage is largest (APSFailure,
  Diabetes130US, GiveMeSomeCredit; MIC has 8 classes).
- Matters when: wide tasks and tasks whose search is short (APSFailure, kddcup09, Diabetes130US, hiva, Bioresponse).
- Effort / risk: S for (a)-(c). With (b) the two classes also get the same feature set, which MINE-06 (a) then
  mines once.
- Verify: `class_features_` and the scores equal to the current ones.

### Rest of `classifiers.py`
- `RuleMineClassifier` (:47-149) and `RuleFineTuneClassifier` (:655-764): thin wrappers. Their cost is the mining of
  `rule_mining.py` (73% of a 5-generation fit on diabetes, MINE-09 to MINE-11) and the genetic classifier's fit
  (`evolutionary_fit`, another auditor's area), which `RuleFineTuneClassifier` runs twice by design. Nothing else
  is computed twice: the partitions are built once and the mined rule base is handed to the first fit only.
- `_build_rule_base` (:496-517): a loop over the selected rules (5 to 30 in the fits above); measured at 0.0% of a
  fit (at most 7 ms). `to_rule_classifier` (:604-652) is the same kind of loop, once per call. Nothing to gain.
- `_scores` (:519-534), `predict`, `predict_proba`: measured, `_scores` on the training rows is at most 0.1% of a
  fit (2-43 ms for 4,000-8,000 rows). Two exact reuses exist and neither is worth a change: the training scores
  that `fit` needs at :462 equal `class_scores` of the pool's firing rows of the selected rules (measured
  `np.array_equal`, it would save that 0.1%); and `membership_matrices` evaluates every term of every selected
  feature although the selected rules use a few (whether one term evaluated alone gives the same floats depends on
  `fuzzy_sets`, not checked: unconfirmed).
- `fit` up to mining (:367-437): one `np.isfinite` pass, one `np.unique`, `construct_partitions` at 0.1-0.3% of a
  fit, `membership_matrices` under 0.1%.

Nothing found: compiled (nothing in this file loops over samples); parallel (only the per-class mutual
information, MINE-08 (c)); numerics-changing (MINE-08 (d) only); startup: `import ex_fuzzy.classifiers` costs 3.6 s
cold on the efficiency cores, of which `sklearn.base` 66%, `pandas` 22% and `sklearn.model_selection` 6.5%
(`bgpy -X importtime -c "import ex_fuzzy.classifiers"`); the package's own modules are a few per cent and pandas is
loaded by scikit-learn in any case, so making the `evolutionary_fit` / `rule_mining` imports lazy would not show.

## ex_fuzzy/ferl_deep.py (545 lines)
Checked: all six categories. Read in full: `_best_cut`, `_ramp`, `DeepFERL` (every method).
Hot paths: per node `_build` calls `_best_cut` once per feature and `n_boot` (25) more times on resamples; every
`_best_cut` is about 25 NumPy calls over the node's `n_eff` samples; the node body makes about ten more passes over
all `n` training samples whatever `n_eff` is. Prediction visits every node with every sample.

Measured with `bgpy profiles/deep_mine_deepferl.py <task> [max_rows] [criterion]` (timers around `_best_cut`,
`np.argsort` inside `ferl_deep`, and the generator's `choice`; default configuration):

| Data | Nodes (leaves) | Sum of `n_eff` over searched nodes / n | Median `n_eff` | `_best_cut`, features | `_best_cut`, bootstrap | `rng.choice` | Rest of `_build` | `np.argsort` (inside both) | `_best_cut` time in nodes under 1,000 samples |
|---|---|---|---|---|---|---|---|---|---|
| synthetic 1500 x 6, 2 classes | 497 (249) | 28.2 | 87 | 12.6% | 53.1% | 20.8% | 13.5% | 9.4% | 98% |
| heloc 5577 x 23 | 1,075 (538) | 29.5 | 132 | 30.8% | 34.4% | 19.1% | 15.7% | 10.8% | 91% |
| GiveMeSomeCredit, 6000 rows x 12 | 495 (248) | 57.4 | 258 | 18.1% | 49.0% | 18.2% | 14.7% | 11.6% | 27% |
| customer_satisfaction, 6000 rows x 22 | 679 (340) | 16.1 | 68 | 25.2% | 32.5% | 18.0% | 24.3% | 8.3% | 79% |

The two leads are confirmed as exact, but the sort is not where the time is: `np.argsort` is 8-12% of a fit. The
time is the 20-odd array passes of `_best_cut` after the sort, repeated `d + 25` times per node, mostly on nodes of
a few hundred samples where each NumPy call costs more than its arithmetic, plus `Generator.choice` (18-21%) and
the passes over all `n` samples (14-24%).

Exact variants were written in the script and each grew a tree equal to the library's node by node (`f`, `center`,
`h`, `lo`, `hi`, `dist`, `support` compared with `np.array_equal`), with the generator left in the same state:

| Data | B: presorted orders | C: B + count bootstrap | D: B + histogram bootstrap, all replicates at once | E: D + feature search in one batch |
|---|---|---|---|---|
| synthetic 1500 x 6, gini | x0.96-1.08 | x1.39-1.46 | x2.72 | x3.33 |
| synthetic 1500 x 6, 3 classes, ordinal, cci | x0.96 | x1.17 | x3.94 | x6.46 |
| heloc 5577 x 23 | x1.03 | x1.10 | x2.09 | x4.92 |
| GiveMeSomeCredit 6000 x 12 | x1.39 | x1.80 | x1.90 | x1.92 |
| customer_satisfaction 6000 x 22 | x1.04 | x1.31 | not run | not run |

(efficiency cores, provisional; the library's own time varied by up to 1.8x between two runs in the same process
under the machine's load, so read these as "about 2x to 5x", not as digits.)

DEEP-01 to DEEP-04 are listed in the order they build on each other (01 uses 02's draws and 03's sorted order, 04
uses 03). By measured share alone the order is DEEP-01 (bootstrap searches, 32-53%), DEEP-04 (feature searches,
13-31%), DEEP-02 (`choice`, 18-21%), DEEP-05 (14-24%, partly), DEEP-03 (the sorts, 8-12%).

### DEEP-01: all bootstrap replicates of a node from one histogram of the draws
- Where: `ferl_deep.py`:239-249 `_build` (the loop at :242-246), `_best_cut` :31-76
- Now: 25 times per node: `self._rng.choice(n_eff, n_eff, p=pw)`, three gathers (`xr[idx]`, `yr[idx]`,
  `np.ones(n_eff)`), then a full `_best_cut`: a stable sort of the resample, two more gathers, two cumulative sums
  and the candidate arithmetic. 32-53% of a fit, plus the 18-21% of `choice`.
- Change: a resample only enters through how many times each sample was drawn, and with unit weights every
  cumulative class weight is an integer count. Per node, for the chosen feature: (1) number the distinct values of
  the node's `x` in ascending order (free from the node's sorted order, DEEP-03) and give each sample the cell
  `value_index * C + class`; (2) draw all replicates (DEEP-02) and histogram them:
  `np.bincount(cell[idx] + replicate * m * C)` reshaped to `(n_boot, m, C)`; (3) `np.cumsum(axis=1)` gives, for every
  replicate and value, the class counts at or below it, `l`; `Wl = l.sum(1)`, `Wr = n_eff - Wl`, `tot` the last row;
  (4) candidates of a replicate are its present values except the largest (exactly `_best_cut`'s boundaries
  `xs[:-1] != xs[1:]`; `ok` is always true there because `Wl >= 1` and `Wr >= 1`); (5) evaluate the gain of all
  candidates of all replicates with the same expressions on `(M, C)` rows, take each replicate's first maximum
  (`argmax` on its slice), keep it if positive, threshold `0.5 * (value + next present value)`.
  `bootstrap_hist` in the script is this, for both criteria.
- Class: bit-identical. The counts are integer-valued doubles (exact in any order up to 2^53), so `l`, `Wl`, `Wr`,
  `tot` equal `_best_cut`'s; the gain is the same elementwise expression and the same C-contiguous row sums over
  the classes; candidates are in the same ascending order, so `argmax` breaks ties the same way; the two operands
  of the threshold are the same two floats; the order of ties inside a resample never mattered because boundaries
  only fall between distinct values; `thetas` are appended in replicate order, so `np.mean` / `np.std` see the same
  list. Requires DEEP-02 for the draws (or the unchanged `choice` calls followed by the same histogram).
- Evidence: measured: identical trees on five data sets (gini and cci, two and three classes, continuous and tied
  columns); variant D against the library x1.9-3.9, variant C (per-replicate counts, no batching) x1.1-1.8
  (efficiency cores, provisional).
- Matters when: every DeepFERL fit with `width="bootstrap"` (the default and the only setting the benchmark
  searches; `n_boot` 10, 25 or 50).
- Effort / risk: M; memory `n_boot x n_eff` for the draws and `n_boot x m x C` for the histogram (32 MB at the
  root of an 80,000-row binary task with continuous columns; chunk the replicates above a budget).
- Verify: `tests/test_ferl_deep.py` pins the trees; add a node-by-node comparison against the current `_build` over
  seeds, criteria and data with ties; time `fit`.

### DEEP-02: draw the resamples without `Generator.choice`
- Where: `ferl_deep.py`:243
- Now: each `choice(n_eff, n_eff, p=pw)` validates `p` (a Kahan sum, a sign test), rebuilds the cumulative
  distribution (`p.cumsum()`, a division), draws `n_eff` uniforms and binary-searches them. 18-21% of a fit.
- Change: once per node `cdf = pw.cumsum(); cdf /= cdf[-1]`; then `U = self._rng.random((n_boot, n_eff))` and
  `idx = cdf.searchsorted(U, side='right')`. This is what `Generator.choice` does internally for `replace=True`
  with `p`, and `random((k, n))` consumes the stream exactly as `k` calls of `random(n)`.
- Class: bit-identical: measured, the four draws of `choice` equal the batched form and the generators are in the
  same state afterwards (printed by the script on every run). It relies on NumPy's implementation of `choice`,
  which the `Generator` compatibility policy does not freeze: keep a test that compares the two on a fixed seed.
- Evidence: measured share above; the saving is the validation, 24 of 25 `cumsum` and the call overhead; the binary
  search remains (it is `n log n` and becomes the largest part of DEEP-01's variant D on large nodes, which is why D
  gains less on GiveMeSomeCredit than on heloc).
- Matters when: as DEEP-01.
- Effort / risk: S.
- Verify: draws equal to `choice` on a fixed seed; trees as DEEP-01.

### DEEP-03: sort each feature once at the root and hand the orders down
- Where: `ferl_deep.py`:42 `_best_cut` (`np.argsort(x, kind="mergesort")`), :228-233 `_build`
- Now: every node copies its region's rows (`self._X[region]`, `n_eff x d`) and stably sorts every feature again.
- Change: `root_orders[f] = np.argsort(X[:, f], kind="mergesort")` once; a node receives its parent's orders and
  filters each to its own region, `order_f = parent_order_f[region[parent_order_f]]` (a child's region is a subset
  of its parent's because `w * ml <= w`), filtered only after the node passed its early exits. The cut search then
  gathers `x`, the class rows and `w` through `order_f` (global row numbers) and continues as today. Filter from the
  parent, not from the root: filtering the root's order costs `n` per feature per node however small the node.
- Class: bit-identical. A stable sort of a subset is the stably sorted whole filtered to the subset (ties are
  broken by row number, and the region keeps rows in ascending order), so `xs`, the gathered class weights and both
  cumulative sums are the same sequences; everything after is unchanged code.
- Evidence: measured: identical trees (variant B); `np.argsort` is 8-12% of a fit and variant B alone measured
  x0.96-1.39, the gain coming on large nodes (GiveMeSomeCredit). Its main value is that DEEP-01 and DEEP-04 need
  the node's sorted order anyway.
- Matters when: large nodes (tens of thousands of samples); a prerequisite of DEEP-01 and DEEP-04.
- Effort / risk: S-M; memory `d x n_eff` row numbers per level of the recursion (use `int32` under 2^31 rows).
- Verify: as DEEP-01.

### DEEP-04: search all features of a node in one batch
- Where: `ferl_deep.py`:231-235 `_build`, `_best_cut` :42-76
- Now: `d` calls of `_best_cut` per node, each about 25 NumPy calls; 79-98% of `_best_cut`'s time is spent in
  nodes under 1,000 samples on three of the four data sets, where call overhead dominates.
- Change: with the node's orders stacked as `G` `(F, n_eff)` (DEEP-03): `cum = np.cumsum(y_oh[G] * w[G][:, :, None],
  axis=1)`, `Wl_arr = np.cumsum(w[G], axis=1)`, boundaries `np.nonzero(XS[:, :-1] != XS[:, 1:])` (feature-major,
  ascending position), the `ok` filter, then the gain of all candidates of all features with the same expressions
  and each feature's own `tot = cum[f, -1]`; the winner is `np.argmax` of the flattened gains, kept if positive.
  Process the features in chunks of a few million elements (`F x n_eff x C`) and keep a chunk's winner only if it is
  strictly greater than the best so far. `search_batch` in the script.
- Class: bit-identical. Each feature's cumulative sums run along the samples in the same order as today
  (`cumsum` along an axis is sequential); the gains are the same elementwise expressions on C-contiguous rows; the
  flattened `argmax` returns the first feature with the largest gain and its first candidate, which is what the
  loop's strict `g > bg` keeps.
- Evidence: measured: identical trees (variant E, gini and cci); E against D x1.2-2.4 on small-node data (heloc
  x2.09 to x4.92, synthetic x2.72 to x3.33 and x3.94 to x6.46), no gain on GiveMeSomeCredit where nodes are large
  (x1.90 to x1.92) (efficiency cores, provisional).
- Matters when: many features and deep trees with small nodes (most tasks; the grid's median default fit is 1.6 s).
- Effort / risk: M; the chunk budget bounds memory at `F x n_eff x C` doubles.
- Verify: as DEEP-01.

### DEEP-05: the node body passes over all n samples about ten times, and computes the class sums twice
- Where: `ferl_deep.py`:211-214 `_leaf`, :217-230 and :255-263 `_build`
- Now: per node, whatever its size: `w.sum()` (:217, already computed by the parent at :257 as `wl.sum()` /
  `wR.sum()`), `(self._y_oh * w[:, None]).sum(0)` at :220 and again at :259 or in `_leaf` :213 (an `(n, C)`
  temporary each time), `w > 1e-6`, three boolean-mask gathers including the `n_eff x d` copy `self._X[region]`
  (:228), `_ramp(self._X[:, bf], ...)` on a strided column (:255), `w * ml`, `w * (1.0 - ml)`, two sums. "Rest of
  `_build`" is 14-24% of a fit.
- Change, in steps: (a) compute the class sums once per node and pass them to `_leaf` and to the internal node's
  `cnt`; pass `wl.sum()` / `wR.sum()` to the children as their `W`; (b) with DEEP-03 the `self._X[region]` copy
  disappears (keep `xr = X[region, bf]` for one column only); (c) keep a Fortran-ordered copy of `X` (or `X.T`
  contiguous) so column reads are contiguous; (d) carry the rows with `w > 0` instead of full-length vectors, so
  every pass costs the node's size. For (d) the class sums stay exact when taken over the node's rows in ascending
  order (a sum over axis 0 of an `(n, C)` array adds the rows one by one, and rows with `w == 0` add `0.0`), but
  `w.sum()` is a pairwise sum over all `n` positions and must either be kept on a scattered full-length vector or be
  reproduced by a pairwise sum that knows the positions.
- Class: (a)-(c) bit-identical (the same expression evaluated once; the same values read from another layout).
  (d) bit-identical for the class sums, rounding-only for `W` unless the full-length pairwise order is reproduced.
- Evidence: measured share (14-24%); (a) and (b) are part of variants B-E; (c), (d) code reading only.
- Matters when: deep trees on large n: thousands of nodes times n (GiveMeSomeCredit).
- Effort / risk: S for (a)-(c); M for (d).
- Verify: as DEEP-01.

### DEEP-06: compiled kernel for the cut search and the bootstrap
- Where: `ferl_deep.py`:31-76, :232-246
- Now / Change: after DEEP-01 to DEEP-04 what remains is gathers, cumulative sums and the binary search of the
  draws. A Cython kernel next to `ex_fuzzy/_ferl_kernels.pyx` can walk a node's sorted rows once per feature,
  accumulating the class weights in the same order as `cumsum` and evaluating the gain only at boundaries, and for
  the bootstrap can turn the uniforms into counts with a guide table instead of a binary search (any method that
  finds the same interval of `cdf` is exact). The class row sums use NumPy's pairwise order only from 8 classes up,
  which the kernel must reproduce or leave to the NumPy path.
- Class: bit-identical if it keeps the accumulation order and the gain expression.
- Evidence: code reading only for the gain; the measured profile says where it would act.
- Matters when: the largest tasks (GiveMeSomeCredit 45 s, APSFailure 20 s, kddcup09 14 s default fits).
- Effort / risk: L.
- Verify: trees against the NumPy path.

### DEEP-07: prediction sends every sample through every node
- Where: `ferl_deep.py`:286-315 `_split`, `_accumulate`; :356-362 `_collect`
- Now: `_accumulate` evaluates the ramp and the support gate on all rows at every node and adds `m * dist` for all
  rows at every leaf: `rows x nodes` work, most of it on rows whose path weight `m` is already 0.
- Change: recurse with the row numbers whose weight is positive: `left, right = _split(node, X[rows], ...)`,
  children get `rows[ml > 0]`, leaves do `out[rows] += m[:, None] * dist`.
- Class: bit-identical: a row with `m == 0` adds `0.0 * dist = 0.0` to non-negative totals, and the leaves are
  still visited in the same order, so each row's additions are the same sequence (measured: `np.array_equal` on
  `predict_proba`).
- Evidence: measured: `predict_proba` on 4,000 rows is 0.4-2.7% of the fit time; the active-row version x1.2-2.3
  (efficiency cores, provisional). Small against a fit, but the benchmark predicts after every configuration and the
  rule protocol calls `node_activation_matrix`.
- Matters when: prediction on large test sets with deep trees; `predict_ds` / `node_activation_matrix` (same
  pattern in `_collect`, where the dense `(rows, nodes)` matrix is the output and only the work per node shrinks).
- Effort / risk: S.
- Verify: `predict_proba` equal on train and held-out rows, with and without `observed_mask`.

### DEEP-08: `leaf_mask` scans the node names pairwise
- Where: `ferl_deep.py`:387-391 `leaf_mask`, called by `predict_ds` (:442, with `leaves_only`), `firing_strength`
  (:409) and through them `predict_credal`, `predict_set`
- Now: `not any(o != n and o.startswith(n + "_") for o in names)` for every name: `K^2` string tests per call,
  whatever the number of rows.
- Change: collect every proper prefix that ends before a `"_"` of every name in a set; a node is a leaf when its
  name is not in the set (`leaf_mask_fast` in `deep_mine_evidence.py`). Or record the leaves while `_collect` walks
  the tree, which knows them.
- Class: bit-identical: the same boolean mask (measured equal).
- Evidence: measured (`bgpy profiles/deep_mine_evidence.py heloc 300`): 236 ms for 1,074 nodes, 91% of a
  `predict_credal` call on 300 rows (260 ms against 24 ms for `predict_proba`); the prefix set takes 3.7 ms (x64,
  efficiency cores, provisional).
- Matters when: every credal, set or evidential prediction of a DeepFERL; the cost is per call, so predicting in
  small batches multiplies it.
- Effort / risk: S.
- Verify: masks equal on fitted trees; `predict_credal` outputs unchanged.

### DEEP-09: `leaves_only` collects every node and then drops the internal ones
- Where: `ferl_deep.py`:356-385 `_collect` / `node_activation_matrix`, :440-444 `predict_ds`
- Now: the default of `predict_credal` and `predict_set` is `leaves_only=True`, but `node_activation_matrix` still
  stacks the firing of all nodes into `(rows, nodes)` and `predict_ds` then copies the leaf columns out
  (`M[:, keep]`): twice the memory and a column-gather for half of it.
- Change: let `_collect` take a `leaves_only` flag and append leaves only (it must still descend through the
  internal nodes); with DEEP-07 it would also visit a node with its active rows only.
- Class: bit-identical: the leaf columns are the same products along the same paths.
- Evidence: code reading only for the saving; `node_activation_matrix` is 9% of `predict_credal` before DEEP-08 and
  most of it after.
- Matters when: evidential prediction on many rows (memory `rows x nodes`: 20,000 rows x 2,000 nodes = 320 MB).
- Effort / risk: S.
- Verify: `M`, `cons`, `names`, `support` equal to the filtered full result.

### DEEP-10 (numerics-changing): options that change the tree
- Where: `ferl_deep.py`:224 (region), :242-246 (bootstrap), :42-76 (candidates)
- Now / Change: listed, not proposed. (a) Candidate thresholds from a fixed number of quantile bins per feature
  instead of every boundary (as gradient-boosting libraries do): a node then costs its samples once, not a sort
  order per feature. (b) Bootstrap on a subsample of large nodes (m-out-of-n), or fewer replicates above a node
  size: `n_boot` is already a searched hyperparameter (10, 25, 50). (c) A larger weight cut-off than `1e-6` for the
  region, or a cap on the ramp width, to limit how many nodes a sample reaches (the cause of GiveMeSomeCredit's
  cost, below). (d) One generator per node (spawned from the parent's) so the two subtrees can be grown in parallel.
- Class: method change, all four: different thresholds, widths or draws, hence different trees.
- Evidence: code reading only.
- Matters when: the largest tasks, if the exact route (DEEP-01 to DEEP-06) is not enough.
- Effort / risk: M each; the port is pinned to `LearnedFuzzyTree` by `tests/test_ferl_deep.py`, so each needs a
  decision on that pin.
- Verify: not identity; accuracy and tree size over the grid.

### DEEP-11: `_fitness` is imported for the CCI criterion only
- Where: `ferl_deep.py`:26 `from ._fitness import _macro_f1`
- Now: `_macro_f1` is used only when `criterion="cci"` (:65-68), but importing `_fitness` loads `rules` and
  `eval_rules`, which load `sklearn.metrics`.
- Change: import it inside the `cci` branch (or once in `fit` when the criterion is `cci`).
- Class: bit-identical.
- Evidence: measured (`bgpy -X importtime -c "import ex_fuzzy.ferl_deep"`): 212 of 3,350 ms (6.3%) of a cold import
  on the efficiency cores; `sklearn.base` is 90% and cannot go.
- Matters when: a process that imports only DeepFERL (worker start-up in a benchmark); nothing once `ex_fuzzy.rules`
  is loaded by anything else.
- Effort / risk: S.
- Verify: import time; `tests/test_ferl_deep.py`.

### Why GiveMeSomeCredit costs 45 s and customer_satisfaction 9 s (grid record, default DeepFERL)

A node costs `d + n_boot` cut searches over its region, the samples with weight above `1e-6`, and the regions of the
two children overlap by the samples inside the ramp. Measured on 6,000-row subsamples of the two fit splits
(`DF_STATS=1 bgpy profiles/deep_mine_deepferl.py <task> 6000`):

| | GiveMeSomeCredit (12 columns) | customer_satisfaction (22 columns) |
|---|---|---|
| Distinct values per column (min / median / max) | 2 / 14 / 5,598 | 2 / 5 / 2,968 |
| Nodes | 495 | 679 |
| Nodes a training row reaches | 67.3 | 17.5 |
| Leaves a training row reaches | 18.8 | 3.6 |
| Rows with weight > 1e-6 per depth 1-12, in units of n | 1.00 1.12 2.17 3.36 4.69 5.92 6.79 7.88 7.79 8.42 8.91 9.26 | 1.00 1.00 1.00 0.99 1.21 1.32 1.57 1.92 1.82 1.89 1.86 1.96 |
| Sum of region sizes over the searched nodes | 57.4 n | 16.1 n |
| Share of `_best_cut` time in nodes of 1,000 samples or more | 73% | 21% |
| Splits whose ramp half-width is at most 0.11% of the node range (the floor) | 16% | 21% |

customer_satisfaction is mostly whole-numbered ratings: a cut between two adjacent ratings has no sample inside its
ramp, so the split is crisp and each sample follows one branch; the first four levels hold about `n` rows each and
the deepest about `2n`. GiveMeSomeCredit splits on heavy-tailed continuous columns, where the bootstrap thresholds
vary and the ramp catches many samples; each level below the third holds 3 to 9 times `n` rows, so a row is
searched in 67 nodes instead of 17. In cut searches that is `57.4 x (12 + 25) = 2,124` region-sized searches per
`n` against `16.1 x (22 + 25) = 757`, a factor 2.8, and 3.2 with the row counts (80,000 against 69,269). The grid
shows 5.2 (45.0 s against 8.7 s); the remainder is consistent with GiveMeSomeCredit's work sitting in large nodes,
where the sort and the binary search of the draws grow as `n log n` and leave the cache, but that part was not
measured at full size. The number of features plays against the observed order (22 against 12 columns), and the
tree sizes are similar: the difference is the overlap of the regions. On that subsample the exact variants D and E both gave x1.9 (its
nodes are large, so batching the features adds nothing); on heloc, where nodes are small, they gave x2.1 and x4.9.
Only DEEP-10 (c) changes the overlap itself.

Nothing found:
- Exact caching between fit and predict: nothing is recomputed that could be kept; `_split` derives the gate from
  two stored floats per node.
- Parallel: the two subtrees of a node are independent except for the shared generator, which the left subtree
  must exhaust before the right one draws: growing them in parallel changes the draws (DEEP-10 (d)). The 25
  replicates of a node are independent once drawn, but they are single NumPy calls after DEEP-01. Features are
  independent in the cut search (DEEP-04 batches them instead).
- Complexity: fitting is `sum of region sizes x (d + n_boot)`, with the sum up to `2^depth x n` in the worst case of
  fully overlapping ramps (measured 16 n to 57 n at depth 12); prediction is `rows x nodes` (DEEP-07) and the
  evidential read-out `rows x nodes x classes` (MINE-13) plus `nodes^2` string tests (DEEP-08, MINE-12).
- `get_tree_stats`, `print_tree`, `n_rules`, `_validate_params`, `_prepare`: one pass over the tree or the input.

## ex_fuzzy/rule_mining.py (296 lines)
Checked: all six categories. Read in full: `_as_array`, `_generate_combinations`, `rule_search`,
`generate_rules_from_itemsets`, `mine_rulebase_support`, `prune_rules_confidence_lift`, `simple_mine_rulebase`,
`multiclass_mine_rulebase`, `simple_multiclass_mine_rulebase`.
Hot paths: one Python iteration per candidate itemset in `rule_search` (a `np.stack`, a minimum and a mean each) and
one per mined rule in `prune_rules_confidence_lift` (a `np.stack`, a boolean-mask copy, two minima, two means).
Only `RuleMineClassifier` and `RuleFineTuneClassifier` call this module (`classifiers.py`:126 and :736); no benchmark
learner does.

Measured with `bgpy profiles/deep_mine_rulemine.py diabetes 5` (`RuleMineClassifier` defaults, 409 x 8, two classes,
5 generations, under cProfile): mining is 73% of the fit (2.95 of 4.05 s): `prune_rules_confidence_lift` 43-45%,
`rule_search` 22%, `generate_rules_from_itemsets` 6-7%; the genetic search costs about 0.14 s per generation, so at
the default 30 generations mining is still about 40% of the fit. It found 7,306 and 6,853 frequent itemsets of the
7,458 that exist, and the fitted model keeps 18 rules.

### MINE-09: the default support threshold of 0 makes the Apriori search exhaustive
- Where: `classifiers.py`:126 `RuleMineClassifier.fit` and :736 `RuleFineTuneClassifier.fit` (they pass
  `self.tolerance`, default 0.0, as `support_threshold`); `rule_mining.py`:99-110 `rule_search`
- Now: an itemset is kept when its support is `> 0.0`, which nearly every itemset satisfies (measured: 95% of all
  itemsets), so nothing is pruned and the work is `K x sum_k C(d, k) T^k` Python iterations, each over the class's
  samples: 7,458 per class at d = 8, T = 3, depth 4; 424,000 per class at d = 20; and every one of them becomes a
  `RuleSimple` object and goes through the pruning loop. `RuleMineClassifier` mines to depth `nAnts` (4);
  `RuleFineTuneClassifier` leaves `max_depth` at 3 although its `nAnts` is also 4.
- Change: complexity trap, quadratic to quartic in the number of features. Exact remedies are MINE-10 and MINE-11
  (they remove the per-itemset Python cost, not the count). Lowering the count needs a positive default threshold,
  which is a method change.
- Class: method change for the threshold; the trap itself is recorded, not fixed.
- Evidence: measured (itemset counts above); the growth with d is code reading only.
- Matters when: `RuleMineClassifier` / `RuleFineTuneClassifier` on more than about 12 features. Not a benchmark learner.
- Effort / risk: S to change a default; it changes which rules are mined.
- Verify: not identity; compare models.

### MINE-10: the confidence and lift pruning recomputes every rule's support from scratch, in a Python loop
- Where: `rule_mining.py`:196-218 `prune_rules_confidence_lift` (the loop at :202-216, `remove_rules` at :218)
- Now: for each of the mined rules (14,159 on diabetes): a `np.stack` of its antecedents' memberships, a boolean-mask
  copy of the class's rows, two minima and two means. The class support it computes is the support `rule_search`
  already computed for that itemset on the same class rows. Then `rule_base.remove_rules(delete_list)` tests
  `ix not in delete_list` against a list (`rules.py`:1277, another auditor's file): quadratic in the rules, at most
  0.32 s of the 2.83 s of pruning here (the profile's total over 504 calls, 2 of them from the pruning, which are
  the two with thousands of rules and nearly every one deleted).
- Change: (a) return each itemset's support from `rule_search` and reuse it as `class_support` (the same per-sample
  minima, in the same order, through the same one-dimensional mean); (b) compute the global support in batches of
  rules of equal length: gather their memberships as `(rules, k, n)`, `min(axis=1)`, `mean(axis=1)` on the
  C-contiguous `(rules, n)` result; (c) pass a set to `remove_rules`, or build the kept list directly.
- Class: (c) bit-identical. (a) bit-identical for Type-1 sets only (memberships are evaluated elementwise, so slicing
  the class rows before or after gives the same values; a minimum is order-safe). For Type-2 and general Type-2
  sets the two functions do not compute the same quantity: `rule_search` (:92-93) takes the minimum over the items
  and then the mean over samples and interval or alpha-cut axes, while the pruning (:192-193, :209-210) averages
  those axes first and then takes the minimum, so (a) must be limited to `fuzzy_type == t1`. (b) bit-identical where a row reduction of a C-contiguous
  array equals the one-dimensional one, which `SPEED_UP.md` ("NumPy's summation order is version dependent") found
  true up to 8,192 samples on every NumPy and for any length from NumPy 2.3; otherwise rounding-only, which can
  move a rule across the confidence or lift threshold.
- Evidence: measured: 43-45% of the profiled fit; `np.stack` alone 0.46 s self time, `remove_rules` 0.32 s.
- Matters when: every `RuleMineClassifier` / `RuleFineTuneClassifier` fit.
- Effort / risk: S for (a), (c); M for (b).
- Verify: the pruned `MasterRuleBase` holds the same rules in the same order.

### MINE-11: `rule_search` rebuilds each itemset's minimum from all its items and evaluates memberships per class
- Where: `rule_mining.py`:83-84 (memberships), :89-93 `support`, :100-107 (levels); :258-262 and :189-194 (the
  memberships are evaluated once per class on the class's rows and once more on all rows for the pruning)
- Now: `support` stacks the `k` membership vectors of a candidate and takes their minimum; a level-`k` candidate is a
  frequent `(k-1)`-itemset plus one item, whose minimum was already computed at the previous level. Memberships of
  every variable are evaluated `K + 1` times in `multiclass_mine_rulebase`.
- Change: keep each frequent itemset's per-sample minimum and extend it with `np.minimum(parent_min, item)` (one
  pass instead of a stack of `k` and a reduction); evaluate all extensions of one parent by one feature as a
  `(T, n)` block; evaluate the memberships once on all rows in `multiclass_mine_rulebase` and slice them per class.
  Drop the stored minima of a level once the next is built (memory `frequent x n_class`).
- Class: bit-identical for the incremental minimum and the shared memberships (order-safe minimum, elementwise
  membership); the batched mean has the same condition as MINE-10 (b).
- Evidence: measured: `rule_search` 22% of the profiled fit, of which `support` 0.99 of 1.32 s;
  `generate_rules_from_itemsets` (:126-133, an array and a list per itemset) another 6-7%.
- Matters when: as MINE-10.
- Effort / risk: S-M.
- Verify: the same list of frequent itemsets in the same order, equal supports.

Nothing found: compiled (the loops disappear with MINE-10 and MINE-11; what is left is NumPy); parallel (classes
are independent in `multiclass_mine_rulebase`, but the work is Python-level and holds the GIL, so threads do not
help and processes would have to pickle the fuzzy variables: not worth it before MINE-10/11); numerics-changing
(none beyond the threshold of MINE-09); startup (`pandas` is imported for annotations only, but scikit-learn and
`utils` import it anyway: no gain). `_generate_combinations` (:43-63) has no caller in the package or the
benchmarks: dead code, no cost.

## ex_fuzzy/_proba.py (119 lines)
Checked: all six categories. Read in full: `_covered`, `_shares`, `_softmax`, `belief_probabilities`,
`fit_belief_weights`.
Hot paths: `fit_belief_weights` runs L-BFGS-B over two weights; each loss evaluation is about ten passes over the
`(covered samples, classes)` arrays. `belief_probabilities` is a few passes per `predict_proba`.

Audited, nothing worth a change found. Measured: `fit_belief_weights` is 0.0-0.6% of a Mine+Search fit on every
task of the table above (5-90 ms on the efficiency cores for 905 to 8,000 rows), and a `predict_proba` spends its
time in the rule firing, not here. What was checked:
- Exact algorithmic / caching: `_covered` (:35) and `_shares` (:39) each compute `beliefs.sum(axis=1)`, so
  `belief_probabilities` (:66-67) sums the rows twice; passing the totals on is bit-identical and saves one pass of
  about six. `fit_belief_weights` builds `_shares` with an all-true mask after filtering, which is already minimal.
  Too small to list as a finding.
- Compiled / parallel: nothing; two parameters and a convex loss.
- Numerics-changing: grouping identical belief rows with counts (MINE-03 found 10-90% distinct rows) would shorten
  each loss evaluation but reorders the mean and the `einsum`, so the fitted weights would differ in the last
  bits: rounding-only, and not worth it at this share.
- Startup: `scipy.optimize` is imported inside `fit_belief_weights` (:89), not at import: already lazy.

## ex_fuzzy/_evidence.py (196 lines)
Checked: all six categories. Read in full: `check_rule`, `route_top_p`, `combine_evidence` (all six rules).
Hot paths: `combine_evidence` builds an `(N, K, C)` array (samples x nodes x classes) for every rule, and the
`hybrid` and incremental rules scan the node names pairwise in Python. Called by `FERL.predict_ds` and
`DeepFERL.predict_ds` / `predict_credal` / `predict_set` / `predict_dirichlet`; not inside any fit.

Measured with `bgpy profiles/deep_mine_evidence.py heloc 300` (a default DeepFERL tree: 1,074 non-root nodes, 538
leaves, 300 rows, 2 classes): `combine_evidence` over all nodes takes 21 ms for `dempster`, 11 ms for `mixture`, 32 ms
for `cautious`, 365-381 ms for the incremental rules and 501 ms for `hybrid`.

### MINE-12: the tree structure is recovered from the node names by quadratic string scans
- Where: `_evidence.py`:117-122 (parents, rules `incremental` / `incremental_local`), :172-173 (leaves) and :177
  (chains), rule `hybrid`
- Now: for every node, a pass over all names with `nk.startswith(nj + "_")` (a string concatenation per pair): `K^2`
  for the parents and the leaves, `leaves x K` for the chains. Independent of the number of samples.
- Change: a dictionary from name to first index; a node's parent is the longest proper prefix ending before a `"_"`
  that is in the dictionary (walk `name.rfind('_')` backwards); a node is a leaf when it is not in the set of all
  such prefixes; a chain is the walk from the leaf to its root. `parents_fast` and `leaf_mask_fast` in the script.
- Class: bit-identical: the same parent (the longest matching name; the first index when names repeat), the same
  leaves, the same chains in the same order.
- Evidence: measured: the parent search timed alone takes 428 ms, the same as a whole incremental call (365-381 ms
  in a separate timing): it is essentially their entire cost. The dictionary walk takes 0.69 ms (x623) and returns
  the same array (efficiency cores, provisional).
- Matters when: `predict_ds` with `rule="incremental"`, `"incremental_local"` or `"hybrid"` on trees of hundreds of
  nodes or more; grows with the square of the tree, so a 5,000-node tree pays about 25 times more per call.
- Effort / risk: S.
- Verify: `parent`, `leaves` and the outputs of `combine_evidence` equal for every rule; `tests/test_ferl_evidence.py`
  pins FERL's outputs.

### MINE-13: the `(N, K, C)` array is built for every rule and is the memory ceiling
- Where: `_evidence.py`:86-87 (`one_minus`, `term`), used only at :92 and :185
- Now: `term = M[:, :, None] * cons[None, :, :] + one_minus[:, :, None]` is computed before the rule is looked at.
  `mixture` and the incremental rules never read it; `dempster` reads it once for a product over the nodes. Memory
  is samples x nodes x classes doubles (20,000 rows x 1,000 leaves x 2 classes = 320 MB), the "samples x rules"
  trap of this module; the incremental rules build a second one (`f_c`, :152).
- Change: (a) compute `term` only in the `dempster`, `cautious` and `hybrid` branches; (b) for `dempster`,
  accumulate over the nodes instead: `Qc *= M[:, k, None] * cons[k] + (1 - M[:, k])[:, None]`, `Qt *= 1 - M[:, k]`
  (`dempster_stream` in the script), and likewise `Qc`, `Qt` of the incremental rules; (c) further, skip the nodes
  a sample does not fire: their factor is exactly 1.0.
- Class: bit-identical. (a) removes unused work. (b) `np.prod` over a middle axis multiplies the nodes in order,
  and the stream multiplies in the same order (measured: belief and ignorance `np.array_equal`). (c) `x * 1.0 == x`.
- Evidence: measured: building `term` is 84-88% of `combine_evidence` for `mixture` and for `dempster` on the
  leaves (4.4 of 5.1-5.3 ms); only 1.6% of the (row, leaf) pairs of the tree are active.
- Matters when: evidential prediction on many rows with deep trees; memory before time.
- Effort / risk: S for (a), (b); M for (c).
- Verify: all five outputs equal for every rule.

### MINE-14: `hybrid` recomputes the cautious mass of shared ancestors for every leaf
- Where: `_evidence.py`:90-96 `_cautious_mass`, :175-180
- Now: for each leaf, `one_minus[:, cols, None] / np.clip(term[:, cols, :], ...)` and a minimum over the whole
  root-to-leaf chain, so an ancestor's ratio is recomputed once per leaf below it: `leaves x depth x N x C`.
- Change: compute the ratio once for all nodes (`(N, K, C)`, or per node on demand) and carry the running minimum
  down the tree, `w_chain(child) = np.minimum(w_chain(parent), w(child))`.
- Class: bit-identical (a minimum is order-safe; the rest of `_cautious_mass` is unchanged per leaf).
- Evidence: code reading only for this part; `hybrid` as a whole measured at 501 ms, of which the name scans of
  MINE-12 are the larger share.
- Matters when: `rule="hybrid"` on deep trees.
- Effort / risk: S-M.
- Verify: outputs of `combine_evidence(rule="hybrid")` equal.

Nothing found: compiled (after MINE-12 and MINE-13 the rules are a few array passes per node); parallel (rows are
independent, but nothing here is long enough to split); numerics-changing (float32 masses would halve the memory
of MINE-13 and change every output: listed, not proposed); startup (imports NumPy only). `route_top_p` (:25-47) is
a sort of `(K, C)` consequents and one `(N, K)` product: nothing to gain.

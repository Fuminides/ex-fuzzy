# protocol

Scripts (all run through `bgpy`, in `speedup/profiles/`; the commands
below are relative to `speedup/`):

- `protocol_replay.py`: replays `benchmark_tabarena.attach_interpretability_report` on one model (report on train
  and test, agreement predict, evidence on train and test, save, gzip, load, reload check) and counts, per stage,
  the calls to `MasterRuleBase.compute_firing_strengths` and `RuleBasedClassifier._inputs`.
- `protocol_mc_split.py`: a replica of `_monte_carlo_log10_p` timed statement by statement (asserted equal to the
  library function), the tests of what keeps the generator's stream, scoring variants.
- `protocol_mc_ab.py`: the library Monte Carlo against a same-stream rewrite and a subset-draw variant, interleaved.
- `protocol_firing_variants.py`: firing of exact imports with dense and sparse rules, a boolean kernel, a tree
  walk; label lookup; the parts of a crisp `rule_evidence`.
- `protocol_fuzzy_firing.py`: firing of the rule form of a DeepFERL by part, and a memo of shared factors.
- `protocol_import_save.py`: cost of `as_rule_classifier` for FERL and DeepFERL, save and load, one-vs-rest.
- `protocol_importtime.txt`: `bgpy -X importtime -c "import ex_fuzzy.rule_protocol"`.

Every number is a share or a ratio of CPU time (`time.process_time`) on the efficiency cores: provisional.

Where this code sits in the benchmark. `rule_report`, `rule_evidence`, `as_rule_classifier(model).complexity()` and
`save_rule_classifier` / `load_rule_classifier` run in `measure` and in `attach_interpretability_report`, which the
equal-time clock does not charge (`benchmarks/equal_time.py:420`: "measure ... not charged"). Nothing in this area
changes how many configurations a learner fits in 600 s. It changes the wall time of the grid: the size counter
builds the rule form of every configuration (up to 200 per unit), and the report, the evidence and the stored
rule form are computed for the one or two selected models of every unit, on the train and the test fold.

Complexity traps of the area, each detailed in a finding below: an n x R float64 firing matrix per consumer
(256 MB at the benchmark's cap `REPORT_MAX_ENTRIES`), computed 17-19 times per selected model (PROT-01) and held in
up to three copies by the evidence (PROT-07); O(P x n) generator calls plus O(P x n x R) scoring in the Monte
Carlo test (PROT-02, PROT-03); O(R x coverage) terms in SciPy's hypergeometric tail (PROT-05); O(n x R_a x R_b)
per pair of fits in the stability comparison (PROT-11); R x d Python operations per firing call for dense rules
on wide data (IMP-05).

## ex_fuzzy/rule_protocol.py (1004 lines)

Checked: all six categories. Read in full: the whole file (`_predictive`, `_coverage`, `_rule_rows`, `rule_report`,
`_labels_index`, `_firing_blocks`, `_enrichment_sums`, `_enrichment_z`, `_benjamini_hochberg`,
`_monte_carlo_log10_p`, `rule_evidence`, `calibrated_p_values`, `permuted_labels`, `null_calibration`,
`label_null_report`, `_regions`, `_fuzzy_jaccard`, `_match`, `_reference`, `match_rules`, `spatial_similarity`,
`_symbolic`, `model_set_stability`, `_resample_rows`, `stability_report` and the helpers).

Hot paths: per model and fold, the firing matrix (samples x rules), recomputed by every consumer. For fuzzy rules,
1999 Fisher-Yates shuffles of all the labels (per permutation x sample), then one BLAS product per chunk of
`2**21 // n` permutations (per rule x sample x permutation). For crisp rules, SciPy's hypergeometric tail: a Python
iteration per rule summing up to its coverage.

### PROT-01: one model on one fold has its firing matrix computed 5-6 times by `rule_report` and twice by `rule_evidence`
- Where: `rule_protocol.py:322` `rule_report` (`_firing`); `:144-145` `_predictive` (`model.predict`,
  `model.predict_proba`); `:210-212` `_rule_rows` (`evalRuleBase.compute_pattern_support` and
  `compute_pattern_confidence`: each calls `compute_firing_strengths`, outside any `_firing_cache_scope`); `:228`
  (`model.explainable_predict`); `:223` (`rule_importance` of a one-vs-rest model, IMP-04); `rule_evidence` `:513`
  and `:556`.
- Now: a winning-rule model: 6 firing computations per `rule_report` (firing, predict, predict_proba, support,
  confidence, explainable_predict); an additive model: 5; a one-vs-rest model of 3 members: 10. `rule_evidence`: 2
  (PROT-04). The benchmark's sequence for one selected model makes 19 (winning rule) or 17 (additive): 6 or 5 per
  report x 2 folds, 2 per evidence x 2 folds, 1 for the agreement predict, 2 for the reload check. Each is
  O(n x conditions) with an n x R float64 result, and each starts with `_inputs` (IMP-01).
- Change: prepare the inputs once and fire once per call, then derive everything from that matrix.
  (a) In `rule_report`: `X_prepared = model.prepare_inputs(X)`, `firing = rule_mixture.rule_firing(model.rule_base,
  X_prepared)`; the scores of an additive model as `model.mixture.scores(firing[start:stop])` over the same row
  blocks `decision_scores` uses now (`rule_import.py:333-337`); the winners of a winning-rule model as
  `rule_base.compute_association_degrees(X_prepared, firing_strengths=firing)` and the same `argmax`; support and
  confidence from `firing` (PROT-06). This needs entry points in `RuleBasedClassifier` that take prepared inputs
  and a firing matrix (IMP-01).
  (b) A smaller step with what the rule base already has: run the body of `rule_report` inside
  `with model.rule_base._firing_cache_scope():` and hand the one `X_prepared` object to every consumer. The cache
  keys on `X is` (`rules.py:2219` `compute_firing_strengths`) and every consumer calls `self._inputs(X)` today, so
  it can never hit; it holds one entry, and an additive model whose scores are computed in blocks would evict it,
  so (a) is the robust form.
  (c) Let `rule_report` and `rule_evidence` accept the firing matrix (or an evaluation object holding `X_prepared`,
  `firing`, `y_index`), so that a caller fires once per fold when both read the same rows: in the benchmark,
  whenever the fold has at most `EVIDENCE_MAX_SAMPLES` rows and n x R is within `REPORT_MAX_ENTRIES`.
- Class: bit-identical. The same function computes the same matrix once; what follows is computed from the same
  values and, with the row blocks of `decision_scores` kept, with the same shapes handed to BLAS. (One `@` over the
  whole matrix in place of the blocks would be rounding-only.)
- Evidence: measured. `bgpy profiles/protocol_replay.py --model tree --n 5000 --d 20`: 19 firing computations,
  62% of the replay. `--model tree --n 20000 --d 170 --fit-n 5000`: 19, 65%, and `_inputs` a further 14%.
  `--model gbm --n 20000 --d 20 --fit-n 5000` (359 rules): 17, 75%. `--model rulefit --n 5000 --d 20 --fit-n 1500`
  (57 rules): 17, 61% of the replay without the source model's own predict. Within `rule_report` the firing is
  65-80% of the stage. Grid record: "rule report about 0.2 s" per unit for 2-3 rules on 40,533 rows.
- Matters when: every unit of every learner with a rule form. Most for crisp models with many rules (unpruned
  trees, RuleFit, boosted rules, FIGS), whose evidence has no Monte Carlo, so the firing is most of what the
  report, the evidence and the reload check cost. For a 3-rule FERL the firing is 2% of the replay and the Monte
  Carlo 91% (PROT-02). Outside the charged clock: grid wall time.
- Effort / risk: M. Every consumer must receive the same prepared array; a one-vs-rest model predicts through its
  members and needs the same treatment (IMP-04); interval Type-2 rule bases keep their own averaging.
- Verify: `json.dumps(report, sort_keys=True)` and the evidence dict equal before and after for a tree, a boosted
  model, a FERL, Mine+Search additive and sufficient, the genetic classifier and a one-vs-rest model; count
  `compute_firing_strengths` calls with the wrapper of `protocol_replay.py` (target: 1 per report and 1 per
  evidence, or 1 per fold with (c)).

### PROT-02: the Monte Carlo test builds an index matrix, gathers the labels through it, and copies the rules' firing columns in every chunk
- Where: `rule_protocol.py:427` and `:431-435` `_monte_carlo_log10_p`.
- Now: per chunk of `2**24 // 8 // n` permutations (51 at n = 40,533: 40 chunks for 1999): `np.tile(np.arange(n))`
  (size x n int64), `rng.permuted` of it, the gather `y_index[...]`, then per label and direction
  `permuted == label`, `target.T.astype(float)` (n x size float64), `kept[:, rules_of].T` (a fancy-index copy of
  n x r, identical in every chunk) and the product. O(P x n) for shuffles, gather and conversions, O(P x n x R)
  for the copy and the product. The permutations are already scored as one matrix product per chunk; the firing
  is not recomputed per permutation or per rule.
- Change: shuffle the labels themselves, `rng.permuted(np.tile(y_index, (size, 1)), axis=1)` with int64 labels (no
  index matrix, no gather), and take `kept[:, rules_of].T` and the thresholds once per (label, direction) group
  before the `while` loop. The rewrite is `same_stream` in `profiles/protocol_mc_ab.py`.
- Class: bit-identical. Stream: measured with `np.array_equal` (`protocol_mc_split.py`, "Stream identity"): the
  permuted label matrix equals the current one when the labels are shuffled directly, as int64, int32, int8,
  uint8 or bool, in place (`out=`), or row by row with `rng.shuffle`, and whatever the chunk split (5 + 1 + 17 rows
  equal one call of 23); the generator's state afterwards is equal. `Generator.permuted` draws one bounded integer
  per element whatever the item size or content. Scoring: the product receives the same arrays in the same
  layout; the counts differ by exactly 0.0 and `log10 p` is equal bit for bit (asserted in `protocol_mc_ab.py`).
- Evidence: measured. `bgpy profiles/protocol_mc_split.py --n 40533 --rules 3 --perms 1999`, shares of the
  function: `rng.permuted` 71%, gather 8.5%, `astype(float)` 7.3%, product 7.2%, `== label` 3.3%, tile 1.5%,
  column copy 0.7%. `--rules 100 --perms 300 --zero-share 0.9`: `permuted` 41%, column copy 25%, product 17%.
  `--rules 300 --perms 150 --zero-share 0.95`: column copy 50%, `permuted` 21%, product 21%.
  End to end, interleaved, `bgpy profiles/protocol_mc_ab.py --n 40533 --rules 3 --perms 600 --label-dtype int64`:
  0.72-0.83 of the library in three runs; `--label-dtype int8`: 0.96-0.98 in three runs (NumPy's shuffle has a
  fast path for 8-byte items only: keep int64); `--rules 300 --perms 102 --zero-share 0.95`: 0.74 (efficiency
  cores, provisional). cProfile of the replay of a 3-rule FERL (`protocol_replay.py --model ferl --n 5000 --d 20`):
  the evidence is 91% of the replay and `_monte_carlo_log10_p` 91% of the evidence. Grid record: 2.0-2.3 s for
  2-3 rules on 40,533 rows: that time is the generator's shuffles, not the scoring, and it does not grow with the
  rules until they are tens.
- Matters when: every model with fuzzy rules (FERL, FERL deep, Mine+Search, the genetic classifier), on train and
  test. The column hoist is what matters for tens to hundreds of fuzzy rules (FERL deep). Outside the charged clock.
- Effort / risk: S; none known. The gain is bounded by the share of the shuffles themselves (PROT-03).
- Verify: `np.array_equal` of `_monte_carlo_log10_p` old and new over seeds, K = 2 and K > 2, rules for and against
  their class (an additive one-vs-rest member), labels unknown to the model (-1), n above and below the chunk;
  then `protocol_mc_ab.py` on the performance cores.

### PROT-03: 71% of the Monte Carlo test is `Generator.permuted` shuffling every label 1999 times; only other draws make that cheaper
- Where: `rule_protocol.py:427` `_monte_carlo_log10_p`; `EVIDENCE_PERMUTATIONS = 1999` at `:75`.
- Now: each permutation is a full Fisher-Yates shuffle of the n labels (n - 1 bounded draws by rejection, n - 1
  swaps), although the statistic of a rule only needs the positions that receive the rule's class. O(P x n)
  generator calls whatever the number of rules, their coverage or the class balance. No exact distribution is
  available for these rules: the hypergeometric tail is exact for 0/1 firing only (and is used, `:536-541`), and
  the firing of FERL, DeepFERL and linguistic rules is continuous.
- Change (each draws other permutations: the Monte Carlo p-values move within their Monte Carlo error and stored
  results are no longer reproduced from the same seed; for the owner to decide):
  (a) Draw, per permutation, only the positions of the rarest class with rules (`Generator.choice` without
  replacement) and sum the firing there; the other class of a binary problem is the complement. `subset_draws` in
  `protocol_mc_ab.py` (plain NumPy, binary labels): 0.09 of the library at 2% positives (`--positive-share 0.02`;
  APSFailure has 1.8%), but 1.2-1.3 of the library at balanced classes and 4.7 with 300 rules, so choose it by
  the class counts, or write it as a compiled kernel (partial Fisher-Yates through NumPy's bit generator C API,
  accumulating the firing as it draws).
  (b) Sequential stopping (Besag and Clifford): after each chunk, stop a rule once it has h exceedances (its
  p-value is then h over the permutations done). Rules that are not significant stop after tens of permutations;
  significant ones still take all 1999.
  (c) One child generator per chunk (`SeedSequence.spawn`) and the chunks in threads: `permuted` and the product
  release the GIL.
  (d) float32 firing and targets in the product: numerics-changing, and worth it with hundreds of rules only.
  (e) A sparse product for rules that fire on few samples (FERL and DeepFERL firing is 89-97% exact zeros):
  through `scipy.sparse` it measured slower than the dense product (1.4-1.5 of the timed replica at 3 and at 300
  rules), so not as is.
- Class: method change for (a), (b), (c): other random draws under the same null hypothesis; (a) also takes one
  class as a complement, which is rounding-only on its counts. (d), (e): rounding-only on the counts; the 1e-9
  tolerance of `:422` makes a flipped comparison unlikely, not impossible.
- Evidence: measured for the 71% (`protocol_mc_split.py`), for (a) (`protocol_mc_ab.py`; largest difference of
  `log10 p` from the library 0.05-0.07 with 600 permutations) and for (e) (last block of `protocol_mc_split.py`);
  (b), (c), (d) code reading only.
- Matters when: as PROT-02; (a) on imbalanced tasks; (b) mostly on null draws (shuffled labels), whose rules are
  not significant on the test fold.
- Effort / risk: M for (a) and (b) (with (b), a stopped rule's p-value has another resolution, which
  Benjamini-Hochberg sees); L for a compiled kernel.
- Verify: no identity to prove. Compare the p-values with the current ones over seeds (agreement within binomial
  error) and check the rejection rate at `alpha` on shuffled labels.

### PROT-04: `rule_evidence` fires the whole model a second time to count the samples covered by significant rules
- Where: `rule_protocol.py:553-558` `rule_evidence` (and `:524`, a second `_enrichment_sums` pass when the matrix
  did not fit `max_kept_entries` and some rule is fuzzy: three passes in that case).
- Now: `_enrichment_sums` has produced every block of the firing matrix (and, with `keep_all`, kept all of it at
  `:380` before the crisp columns are dropped at `:518`); `coverage_significant` then runs `_firing_blocks` again
  to read `block[:, significant] > 0`, a fancy-index copy of the significant columns of each block.
- Change: with `keep_all` (always the case under the benchmark's limits up to 413 rules at 40,533 rows), keep the
  matrix until `significant` is known and take `(kept[:, significant] > 0).any(axis=1)` from it; otherwise have
  the first pass store a boolean "fired" matrix (1 byte per entry). With PROT-01 (c) the matrix is passed in.
- Class: bit-identical: a boolean `any` over the same values.
- Evidence: measured. `bgpy profiles/protocol_firing_variants.py --model gbm --n 20000 --d 20`: one firing pass is
  49% of a crisp `rule_evidence` (352 rules); `--model tree --n 20000 --d 170 --leaves 30`: 30%; `--model tree
  --n 20000 --d 20 --leaves 400`: 41%; the pass is done twice. Replay: 2 firing computations per `rule_evidence`,
  42-61% of the stage for crisp models.
- Matters when: crisp models (trees, RuleFit, boosted rules, FIGS, RIPPER), whose evidence is two firing passes
  plus the hypergeometric tail; negligible next to the Monte Carlo for fuzzy ones.
- Effort / risk: S.
- Verify: `rule_evidence` dicts equal before and after, for crisp and fuzzy models and with `max_kept_entries`
  small enough to force the two-pass branch.

### PROT-05: the exact test is SciPy's `hypergeom.logsf`, a Python iteration per rule over up to `coverage` terms
- Where: `rule_protocol.py:540` `rule_evidence`.
- Now: `hypergeom.logsf(successes - 1, n, n_class, draws)` runs, per rule, `logsumexp(logpmf(arange(k + 1,
  draws + 1)))` or `log1p(-exp(logcdf(...)))` (SciPy's `_discrete_distns.py:708` `_logsf`; the cProfile shows one
  `logsumexp` or `logcdf` call per rule): O(R x coverage) `betaln` evaluations.
- Change: one vectorised, compiled `tail = hypergeom.sf(...)` and `np.log(tail)`; call `logsf` only for the rules
  whose tail is below a floor such as 1e-250, where `sf` underflows.
- Class: rounding-only. Largest relative difference of `log p` measured: 2e-11 to 4e-11; a q-value could cross
  `alpha` only at such a near-tie.
- Evidence: measured. `protocol_firing_variants.py --model gbm`: `logsf` 19.7% of a crisp `rule_evidence` (352
  rules, n = 20,000), the `sf` route 7.4% (93 rules below the floor); trees: 5.3% and 8.2% against 2.4% and 2.3%.
  cProfile of `protocol_replay.py`: `logsf` is 48% of `rule_evidence` for a 30-leaf tree on 5,000 rows and 23%
  for 359 rules on 20,000 rows.
- Matters when: crisp models with hundreds of rules on large folds (cost grows as rules x coverage).
- Effort / risk: S; the floor must stay far above the smallest positive float.
- Verify: `np.allclose(new, old, rtol=1e-9, atol=0)` of `log10_p_value` and equal `n_significant` on the rule
  forms the grid has stored.

### PROT-06: support and confidence go through `evalRuleBase`, a Python iteration per rule that compares all the labels
- Where: `rule_protocol.py:209-212` `_rule_rows`; the vectorised form is already there for the other branch,
  `:216-220`.
- Now: beside their two firing computations (PROT-01), `compute_pattern_support` and `compute_pattern_confidence`
  (`eval_rules.py:98`, `:198`) loop over the rules; each iteration compares the n labels with the rule's
  consequent, multiplies or masks one column and reduces it: O(R x n) in R Python iterations, twice.
- Change: for a crisp firing matrix, use the `else` branch for every model: `matched = (firing * match).sum(axis=0)`,
  `support = matched / n`, `confidence = matched / totals`; or `by_class = firing.T @ onehot` once, shared with the
  evidence (`:374`). For fuzzy firing keep one pairwise 1-D sum per rule over a contiguous copy
  (`np.ascontiguousarray(firing.T)` and a loop over its rows).
- Class: bit-identical for crisp firing (sums of 0/1 values are counts, exact in any order; the divisions are the
  same). For fuzzy firing a 2-D reduction over axis 0 adds the rows in sequence while `evalRuleBase` sums a 1-D
  product pairwise: rounding-only unless the per-rule 1-D sums are kept.
- Evidence: measured. cProfile of `protocol_replay.py --model gbm --n 20000 --d 20 --fit-n 5000`: the two methods'
  own time is 0.43 s of the 4.55 s of `rule_report` (9%), beyond their firing; with the firing they are 2.0 s (44%).
- Matters when: models with hundreds of rules on large folds.
- Effort / risk: S; `evalRuleBase` averages the two bounds of interval Type-2 firing: keep its path for those.
- Verify: the `rules` rows of the report equal before and after, crisp and fuzzy.

### PROT-07: `_enrichment_sums` keeps and copies every firing column to find out that none is fuzzy, and reads each block six times
- Where: `rule_protocol.py:369-385` `_enrichment_sums`; `:512-518` `rule_evidence`.
- Now: with `keep_all`, `block[:, keep]` (a boolean-mask copy of the whole block), `np.concatenate(kept)` (a second
  copy) and `sums['kept'][:, fuzzy]` (a third; empty for a crisp model): up to three n x R x 8-byte arrays, 128 MB
  each at the limit, alive next to the block. Each block is read by `block.T @ onehot`, `block.sum`,
  `np.square(block).sum`, `(block > 0).sum`, and `(block == 0) | (block == 1)` (three temporaries).
- Change: compute the block's crispness first and keep only the columns not crisp so far (none for an exact
  import); when one block holds all the samples keep the block itself; for crisp columns `total`, `squares` and
  `covered` are one count.
- Class: bit-identical (the kept values are the same; counts of 0/1 values are exact).
- Evidence: measured: no time difference beyond noise between keeping every column and none (45.5% against 43.6%
  of the evidence at 352 rules, 47.2% against 39.1% at 30, 47.8% against 50.3% at 400): the saving is memory, two
  to three n x R copies.
- Matters when: large crisp models near `max_kept_entries`; as memory, where several workers share the machine.
- Effort / risk: S.
- Verify: `rule_evidence` dicts equal; peak memory with `tracemalloc` on a 2**24-entry case.

### PROT-08: labels become class indexes through a Python dict lookup per sample, in every call
- Where: `rule_protocol.py:319-320` `rule_report`; `:343-344` `_labels_index`.
- Now: `np.array([lookup.get(label, -1) for label in y.tolist()])`: O(n) Python operations per report and per
  evidence, on each fold.
- Change: `np.searchsorted` on the sorted classes, an equality check, -1 for the misses; the dict as fallback for
  labels that do not sort. Or accept indexes from a caller that has them.
- Class: bit-identical (integers).
- Evidence: measured (`protocol_firing_variants.py`, n = 20,000): the vectorised lookup takes 0.09-0.17 of the dict
  loop; the dict loop is 0.4% (352 rules) to 5.4% (30 rules, d = 170) of one firing computation.
- Matters when: small rule bases on large folds; milliseconds per call.
- Effort / risk: S; mixed-type labels.
- Verify: `np.array_equal` on string, integer and boolean labels, with labels unknown to the model.

### PROT-09: `_predictive` pays scikit-learn's validation for `log_loss` and one `roc_auc_score` per class
- Where: `rule_protocol.py:155-167` `_predictive`; `:147` and `:150` (a pass over `y_index` per class, twice).
- Now: `log_loss` validates and one-hot encodes; `roc_auc_score` runs once per class (K sorts of n, K rounds of
  input validation); `present` and `recalls` are 2K boolean passes.
- Change: `np.bincount` for the class counts and the per-class hits. Replacing the two metrics by direct formulas
  is possible but not advised: it would be rounding-only against scikit-learn.
- Class: bit-identical for the `bincount` part.
- Evidence: measured: scikit-learn's metric calls are 11% of the replay of a 30-leaf tree on 5,000 rows (cProfile,
  0.040 s of 0.354 s) and most of what `rule_report` costs beyond the firing for a 3-rule FERL (0.037 s of
  0.066 s); negligible for large models.
- Matters when: small models on small folds (most units), where the whole report is tens of milliseconds.
- Effort / risk: S.
- Verify: `predictive` dict equal.

### PROT-10: `null_calibration` runs the full naive evidence, Monte Carlo included, for every refit on shuffled labels
- Where: `rule_protocol.py:670-676` `null_calibration`.
- Now: per draw, `rule_evidence` (2 firing computations and, for fuzzy rules, 1999 permutations) and
  `null_model.predict(X)` (a third firing computation, another `_inputs`). Nothing is refitted here. The calibrated
  p-values use only `max_z` of each draw (`:673`, `:677`), which `_enrichment_z` computes without any random draw;
  the Monte Carlo of the refits feeds `null_n_naive_significant` only. Label-independent work repeated per draw:
  the conversion of `X` (the firing depends on each refit's rules, so it cannot be shared between draws).
- Change: (a) share the firing between the evidence and the prediction of each refit (PROT-01); (b) prepare `X`
  once for the refits that share an `input_dtype`; (c) an argument that skips the naive Monte Carlo of the refits
  and returns `null_n_naive_significant` as None for fuzzy refits. The naive evidence of the real model is drawn
  first (`:668`), so its p-values do not move.
- Class: (a), (b) bit-identical; (c) method change (an output is no longer computed).
- Evidence: code reading only. The benchmark calls neither `null_calibration` nor `label_null_report`: its null
  draws are units of their own and it uses `permuted_labels` only (`benchmark_tabarena.py:1587`, `:1670`).
- Matters when: library users calibrating fuzzy rule bases: n_draws times the cost of PROT-02.
- Effort / risk: S.
- Verify: (a), (b): equal dicts; (c): `naive`, `null_max_z` and the calibrated p-values equal.

### PROT-11: the stability comparison is O(n x R_a x R_b) per pair of fits over dense firing matrices kept for every fit
- Where: `rule_protocol.py:737-754` `_fuzzy_jaccard`; `:757-782` `_match`; `:917-921` `model_set_stability`.
- Now: crisp rule sets: `A.T @ B` in float32 per class and pair (n x R_a x R_b multiply-adds); fuzzy ones:
  `np.minimum(block, B[:, None, :]).sum(axis=0)` over 128 MB temporaries; m (m - 1) / 2 pairs. Each fit is fired
  twice (`predict` at `:917`, `_regions` at `:918`) and its n x R matrix is held while the pairs are compared
  (memory n x R x fits). `_match` copies `firing[:, of_a]` per class and pair, and builds the masks with Python
  comparisons of the labels.
- Change: slice the columns of each class once per fit (rules are stored by class: contiguous views); share the
  firing between `predict` and `_regions` (PROT-01); for crisp sets whose rules partition the samples per tree,
  count shared samples with one `np.bincount` over (rule of a, rule of b) per pair of trees, O(n) instead of
  O(n x R_a x R_b) (needs the fired-rule index of IMP-02).
- Class: bit-identical (the float32 product counts integers below 2**24 exactly; a `bincount` gives the same
  integers; a view holds the same values as a copy).
- Evidence: code reading only; not called by the benchmark.
- Matters when: `stability_report` and `model_set_stability` of large exact imports.
- Effort / risk: M.
- Verify: `model_set_stability` dicts equal.

Nothing found:
- Compiled: no Python loop over samples in this file (the label lookup of PROT-08 aside). The candidates for a
  kernel are the shuffles (PROT-03 a) and the firing, which lives in `rules.py`.
- Parallel: beyond PROT-03 (c): the refits of `label_null_report` (`:718`) and `stability_report` (`:995-997`) are
  independent `fit` calls (the resamples come from one generator and can be drawn first), and the pairs of
  `model_set_stability` are independent. None would pay in the benchmark, whose workers are single-threaded by
  design and which calls none of the three.
- Startup: measured (`protocol_importtime.txt`): `import ex_fuzzy.rule_protocol` is 88% `sklearn.base` (which
  `rule_import.py:38` needs for the estimator base classes, as every Ex-Fuzzy estimator does), 5% the rest of
  `sklearn.metrics` (imported at module level by `eval_rules.py:7`, which this file uses in `_rule_rows` only),
  5% NumPy, 0.3% Ex-Fuzzy's own modules. `scipy.stats.hypergeom`, `sklearn.metrics` and `scipy.optimize` are
  already imported inside the functions that use them (`:141`, `:496`, `:664`, `:760`). Nothing to gain for a
  process that has scikit-learn loaded.
- Exact reuse checked and too small for a finding: `rule_condition_arrays` runs twice per report (`complexity()`
  and `:233`): 0.1-0.4% of the replay; `_terms_kind`, `rl.antecedent_text` per rule and the row dicts do not show
  in the profiles; `_coverage` makes five passes over the firing matrix, under 1% of the report.

## ex_fuzzy/rule_import.py (1504 lines)

Checked: all six categories. Read in full: the whole file.

Hot paths: `RuleBasedClassifier._inputs` (three passes over all the columns per call) and the firing of the rule
base behind every `predict`, `predict_proba`, `firing`, `decision_scores` and `explainable_predict`: per distinct
term, a membership vector over the samples (two comparisons for an interval, a product of factors for a fuzzy
tree); per rule, one Python iteration that reduces an n x conditions scratch. No Python loop over samples. The
importers run once per `as_rule_classifier` call, O(leaves x depth) Python operations, plus R x d for dense rules.

### IMP-01: every public method prepares the inputs and fires the rules on its own; nothing computed can be handed in
- Where: `rule_import.py:296-303` `_inputs`; `:312-315` `firing`; `:323-337` `decision_scores`; `:347-357` `predict`;
  `:360-394` `predict_proba`; `:397-402` `explainable_predict`; also `:1312-1316` `surrogate_fidelity` (`predict`
  then `predict_proba` of the same model on the same `X`).
- Now: `_inputs` makes `X.astype(input_dtype)`, `.astype(float)` and `np.isnan(X).any()` over all d columns on
  every call, whatever the number of features the rules use; `predict` and `predict_proba` each compute the
  firing (an additive model: `decision_scores` once in each). The protocol calls four or five of these methods on
  the same `X` (PROT-01).
- Change: private entry points that take prepared inputs and, optionally, the firing matrix (scores from firing,
  labels from scores, winners from firing, probabilities from either), used by the public methods and by
  `rule_protocol`; a method that needs both labels and probabilities fires once. Keep the NaN check on the whole
  array (it is the documented error), done once.
- Class: bit-identical (the same conversions and kernels, called once).
- Evidence: measured. `bgpy profiles/protocol_replay.py --model tree --n 20000 --d 170 --fit-n 5000`: `_inputs` is
  called 17 times in the replay of one model and takes 14% of it (30 rules over 16 of the 170 features); 0.3-2% at
  d = 20. `protocol_firing_variants.py --model tree --n 2000 --d 1700 --fit-n 2000 --leaves 30`: `_inputs` is 38% of
  one firing computation.
- Matters when: wide tasks with small rule bases (APSFailure 170 features, kddcup09 212, hiva 1617, Bioresponse
  1776); and it is what PROT-01 needs.
- Effort / risk: M; `OneVsRestRuleClassifier` overrides `predict` and `predict_proba` (IMP-04).
- Verify: labels and probabilities `np.array_equal` for every model kind; count `_inputs` calls.

### IMP-02: an imported tree is evaluated as R independent rules into an n x R float64 matrix, where a walk gives the leaf of each sample
- Where: `rule_import.py:613-632` `_tree_leaves`, `:688-693` `_import_leaves`, `:1202-1241` `import_ensemble` (the
  import keeps the leaves' intervals and drops the tree); `:312` `firing` and `:357` `predict` then run
  `rules.py:1387` `_loop_rule_firing` and `fuzzy_sets.py:1664` `_term_memberships` (other auditors' files).
- Now: each distinct `(low, high]` of a feature is a term, evaluated once per call with two comparisons of the
  column (not once per rule: 770 terms for the 2,826 conditions of a 400-leaf tree, 422 for the 858 conditions of
  352 boosted leaves; leaves that share a threshold seldom share both bounds). Each leaf is a rule, reduced over
  its conditions in one Python iteration. O(n x (terms + conditions)) time and n x R x 8 bytes, against
  O(n x depth) and n integers for a walk. The interval memberships are 16-32% of a dense firing computation, the
  per-rule loop most of the rest.
- Change: keep on the `RuleBasedClassifier` of an exact tree import a private router: the source tree's
  `children_left`, `children_right`, `feature`, `threshold` and the map leaf -> rule of `rule_base.get_rules()`
  (one per tree of an ensemble). A winning-rule tree then predicts by table lookup of the fired rule; the
  protocol's quantities for a partition (coverage, overlap, support, confidence, win share, class counts per rule,
  the hypergeometric inputs) are `np.bincount` over the leaf index; where a firing matrix is still required it is
  a scatter of ones, and it can be boolean for any crisp model (1 byte per entry, converted to float64 only for
  `firing @ coef_`). The router is not in the saved form: a reloaded model uses the general kernel unless the
  format gains an optional field.
- Class: bit-identical for the firing matrix, the labels, a tree's probabilities and every count: 0/1 values and
  table lookups, with the float32 rounding of `_inputs` and the `<=` of the walk being those of the intervals.
  Summing an additive ensemble's weights leaf by leaf in place of `firing @ coef_` would be rounding-only: keep the
  product there.
- Evidence: measured. `bgpy profiles/protocol_firing_variants.py --model tree --n 20000 --d 20 --leaves 400`:
  scikit-learn's `tree_.apply`, float32 conversion included, takes 0.003 of the library's firing; `--d 170
  --leaves 30`: 0.098; `--n 2000 --d 1700 --fit-n 2000 --leaves 30`: 0.075. The same script shows that NumPy alone
  does not get there on narrow data: a boolean kernel that evaluates each distinct interval once and reduces with
  `np.logical_and.reduceat` takes 0.88-1.00 of the dense firing at d = 20 and 170 (equal output), so the gain needs
  the tree structure or a compiled kernel.
- Matters when: `sklearn-tree` (its default configuration is an unpruned tree: thousands of leaves on the large
  tasks, where the report already subsamples rows to stay within `REPORT_MAX_ENTRIES`), `imodels-hstree`, and the
  trees inside FIGS and boosted rules. Outside the charged clock.
- Effort / risk: L: two code paths that must agree; leaves merged as duplicates need the map; a NumPy walk is
  depth rounds of fancy indexing (or `tree_.apply` while the source tree is at hand).
- Verify: `np.array_equal(model.firing(X), scatter)` and equal report and evidence dicts on trees of several
  depths, with inputs on both sides of float32 ties with thresholds.

### IMP-03: the rule form of a fuzzy tree evaluates every shared test once per term that contains it
- Where: `rule_import.py:925-929` `_condition`; `:975-978` `import_ferl`; `:1009-1024` `import_deep_ferl`; `:880-884`
  `additive_fuzzy_rule_classifier` (terms are merged only when the whole product has the same text); evaluated by
  `fuzzy_sets.py:581` `productFS.membership`.
- Now: each rule's condition on a feature is a `productFS` of the ramps (and support gates) along its path. A
  node's ramp is a factor of the conditions of its descendants and is evaluated again in each of their terms: the
  rule form of a DeepFERL of depth 12 (302 leaves) has 549 terms holding 2,000 factors, of which 903 are distinct
  objects (the importer already passes the same factor objects down the path). The memberships are computed once
  per distinct term, not per rule.
- Change: within one `compute_memberships` call of a variable, memoise each factor's membership vector by object
  identity and multiply in the same path order; also memoise prefixes, since a child's condition on a feature is
  its parent's times one factor.
- Class: bit-identical: each product is taken left to right from the same factor values (a memoised factor is the
  same array, a memoised prefix the same partial product). Measured `np.array_equal`: True for both memos.
- Evidence: measured. `bgpy profiles/protocol_fuzzy_firing.py --model deepferl --depth 12 --n 10000`: the terms'
  memberships are 54% of `firing(X)` and the rule loop 46%; with a factor memo the memberships take 0.49 of their
  time (27.5% of the firing saved), with factors and prefixes 0.45 (29.9%). The rule form's `predict_proba` takes
  1.9-2.6 times the DeepFERL's own.
- Matters when: FERL deep (hundreds of leaves) and FERL with learned splits, in every report, evidence and reload
  check.
- Effort / risk: M; the memo belongs in `fuzzy_sets.py` (`fuzzyVariable._term_memberships`, another auditor's
  file); the importers only have to keep sharing the factor objects, which `walk` does and `_ramp_set` per branch
  preserves.
- Verify: `np.array_equal` of `firing(X)` before and after, FERL fixed and learned splits, DeepFERL with and
  without `bounded_support`.

### IMP-04: a one-vs-rest model fires every member for each of `predict`, `predict_proba` and `rule_importance`, beside the union rule base
- Where: `rule_import.py:537-550` `_positive`, `predict_proba`, `predict`; `:557-576` `rule_importance`.
- Now: `predict` calls `predict_proba`, which calls every member's `predict_proba` (own `_inputs`, own firing);
  `rule_importance` fires every member again (`member.firing(X)` or `explainable_predict`); the protocol also fires
  the union rule base, whose columns are the members' columns in the order of `member_rule_`.
- Change: fire each member once per `X` and derive its probabilities and its importance from that matrix (the
  entry points of IMP-01); build the union's firing matrix from the members' matrices reordered by `member_rule_`
  instead of firing the union.
- Class: bit-identical for the members' outputs. The union's columns equal the members' when `_union_rule_base`
  rewrote the same conditions: it copies the same `(low, high]` for crisp members and the same terms for
  linguistic ones; to be asserted, since duplicates within a class are dropped.
- Evidence: measured. `bgpy profiles/protocol_import_save.py --part ovr --k 3 --n 5000` (3 trees, 90 rules): 10
  firing computations in one `rule_report` (1 union + 3 members x 3), 67.5% of the report.
- Matters when: binary-only learners on tasks with three or more classes: RuleFit, RIPPER and boosted rules on 8
  of the 38 tasks.
- Effort / risk: M.
- Verify: equal report and evidence dicts for a three-class one-vs-rest model, additive and winning-rule members.

### IMP-05: the rule format is chosen for memory only; on wide data dense rules cost R x d Python operations in every firing, import, size count and save
- Where: `rule_import.py:109` `_master_rule_base`, `:209` `rule_base_from_intervals`, `:1471` `load_rule_classifier`
  (all `rl.resolve_rule_format('auto', ...)`, dense until the antecedent lists exceed 16 MB: 1,228 rules at
  d = 1,700); `:85-94` `_make_rule`.
- Now: an imported rule arrives as a `{feature: code}` dict with a handful of conditions, and is expanded to a
  list of d codes: `RuleSimple.__init__` (`list(map(int, ...))`), hashing through `tuple(antecedents)`,
  `rule_condition_arrays` and, in every firing call, `rules.py:540` `_used_feature_mask` and `:503` `_rule_items`
  then iterate R x d codes in Python.
- Change: in 'auto', choose sparse rules also when d is large against the conditions per rule and the number of
  samples is not (the importers know R, d and the conditions; a threshold on d alone, a few hundred features,
  covers the measured cases). The alternative that keeps dense rules is to cache the rules' condition arrays on
  the rule base (`rules.py`, another auditor's file).
- Class: bit-identical: both formats give `np.array_equal` firing and probabilities (measured in each run below).
- Evidence: measured, 383-391 boosted rules over 1,700 features (`protocol_firing_variants.py --model gbm --n 2000
  --d 1700 --fit-n 2000`, `protocol_import_save.py --part save --d 1700 --n 2000`, and a one-off timing of the
  import): firing with sparse rules 0.58 of dense (0.83 for a 30-leaf tree); `as_rule_classifier` 0.43;
  `complexity()` 0.01; saved text 154,438 characters against 2,747,907; save + gzip + load 0.50 of one `predict(X)`
  against 1.89. The opposite holds on narrow data with many samples: sparse firing is 1.6-1.7 of dense at d = 20
  and 1.95 at d = 170 (n = 20,000), so the rule must depend on d and n, not be "always sparse".
- Matters when: hiva_agnostic (1,617 features) and Bioresponse (1,776), about 2,000 training rows each: every
  configuration's size count and every report of the imported learners and of Mine+Search's rule form (which makes
  the same 'auto' choice in `classifiers.py`).
- Effort / risk: S; a format switch changes the version of the saved text (2 instead of 1), not the model.
- Verify: `np.array_equal` of firing, labels and probabilities in both formats; time the size count on a
  1,700-feature task.

### IMP-06: save and load write and parse a code per feature for dense rules, and a one-vs-rest model is serialised twice
- Where: `rule_import.py:1414-1424` `save_rule_classifier` (`antecedents=list(rule.antecedents)`, -1 included);
  `:1406-1408` and `:1463-1465` (each member is dumped to text and parsed back, in both directions); `:1428` and
  `:1466` (the variables of all d features, used or not, are printed and parsed).
- Now: a dense model writes R x d integers (2.7 MB of JSON for 383 rules over 1,700 features) that `json.loads`
  parses back (48% of the load) and `RuleSimple.__init__` converts again (23%); version 3 costs two extra JSON
  encodings and decodings per member.
- Change: write the conditions of every rule as version 2 does, with the rule format recorded so that the loaded
  rules are in the saved format; split both functions into a builder and a reader of dicts, called recursively for
  the members.
- Class: bit-identical models after loading (the same codes and floats; reloaded probabilities measured equal);
  the saved text of dense models changes, and older library versions would not read it.
- Evidence: measured. `bgpy profiles/protocol_import_save.py --part save --d 1700 --n 2000`: dense text 17.8 times
  the sparse text; save + gzip + load 1.89 of one `predict(X)` against 0.50; cProfile of the load: `json.loads`
  0.147 s, `RuleSimple.__init__` 0.071 s, `load_fuzzy_variables` 0.067 s of 0.306 s. `--part ovr`: `json.loads` is
  10% of a save + load of a 3-member model. At d = 20 the whole of save + gzip + load is 0.3-1.2% of the replay.
- Matters when: wide tasks; one rule form is stored and reloaded for every selected model and for the best model
  at every budget (`benchmark_tabarena.py:1407`, `_store_rule_form`).
- Effort / risk: S.
- Verify: reloaded labels and probabilities `np.array_equal`; old files of versions 1, 2 and 3 still load.

### IMP-07: `as_rule_classifier` rebuilds the rule form on every call, and the fuzzy importers key their terms by formatted text
- Where: `rule_import.py:1275-1276` `as_rule_classifier` (`to_rule_classifier()` each time); `:882`
  `additive_fuzzy_rule_classifier` (`persistence._exact_set_line(fuzzy_set).split(';', 1)[1]` per condition).
- Now: the benchmark builds the rule form of every configuration to count its size (`size_ferl`, `size_deep_ferl`,
  `size_association`, `size_genetic`, `size_imported`: `as_rule_classifier(model).complexity()`) and again for the
  report of the selected ones. For a fuzzy tree each condition is serialised (`repr` of every parameter of every
  factor) only to find equal terms.
- Change: (a) key the terms by a tuple `(kind, parameters...)` per factor; (b) keep the rule form built for the
  size (in the benchmark's entry, or memoised on the fitted model and dropped by `fit`).
- Class: bit-identical, with one case to settle for (a): text tells -0.0 from 0.0 and a tuple does not, so two
  terms that differ only in the sign of a zero would merge (their memberships are equal).
- Evidence: measured. `bgpy profiles/protocol_import_save.py --part deepferl`: the import is 1.3-1.6% of the fit and
  0.8-0.9 of one `predict(X)` of the source on 3,000 rows; `_exact_set_line` is 46% of it (cProfile, 302 leaves).
  `--part ferl`: under 0.1% of the fit. In the replays `as_rule_classifier` is 0.1-3.5% of the replay.
- Matters when: FERL deep, once per configuration (uncharged). Small.
- Effort / risk: S.
- Verify: `save_rule_classifier` text of the import equal before and after.

### IMP-08: `predict_proba` of a winning-rule model without rule distributions copies the columns of each class
- Where: `rule_import.py:386-392` `predict_proba`.
- Now: `degrees[:, consequents == consequent]` is a boolean-mask copy of the class's columns, once per class: one
  more n x R copy per call.
- Change: the rules of `get_rules()` are stored by class, so a class's columns are a contiguous slice:
  `degrees[:, start:stop].max(axis=1)`, or `np.maximum.reduceat(degrees, starts, axis=1)` for the classes with
  rules.
- Class: bit-identical (`max` over the same values).
- Evidence: code reading only.
- Matters when: the rule forms of the genetic classifier and of sufficient Mine+Search (winning rule, no rule
  distributions), in the report's `predict_proba`.
- Effort / risk: S.
- Verify: `np.array_equal` of the probabilities, with a class without rules.

### IMP-09: snapping recomputes a variable's memberships for each distinct interval, though they do not depend on it
- Where: `rule_import.py:642-652` `_snap_condition`, called at `:667` and `:1052`.
- Now: for every distinct `(feature, interval)`, `variable.compute_memberships(x)` (terms x n) is recomputed; an
  ensemble has thousands of distinct intervals per feature.
- Change: cache the memberships per feature; per interval only `inside`, `minimum`, `maximum` and the two sums
  remain. (`union = sum(memberships) + sum(inside) - overlap` would save a pass but is rounding-only.)
- Class: bit-identical with the cache alone.
- Evidence: code reading only; the benchmark does not use snapped imports.
- Matters when: `import_ensemble(..., partitions=...)`, `import_tree(..., partitions=...)`, `fit_surrogate` with
  partitions.
- Effort / risk: S.
- Verify: equal snapped rule bases (`save_rule_classifier` text).

### IMP-10: small per-rule and per-tree overheads of the exact importers
- Where: `rule_import.py:141-147` `_normalise_rules` and `:807-808` `additive_rule_classifier` (`np.isinf` on Python
  floats, twice per condition); `:60-67` `_interval_name` (the same, per term); `:219` (an interval variable for
  each of the d features, used or not); `:1219` `import_ensemble` (`tree.predict` of a two-row probe per boosted
  tree, with scikit-learn's validation); `:630-631` `_tree_leaves` (a dict copy per node).
- Now: O(conditions) NumPy scalar calls, O(d) variable objects and O(trees) validated predictions per import.
- Change: `math.isinf`; `tree.tree_.predict(probe.astype(np.float32))` or one `model.decision_function` pair in
  place of the per-tree `predict`; nothing for the variables short of sharing one "any" term.
- Class: bit-identical (`math.isinf` and `np.isinf` agree on floats; `tree_.predict` is what `predict` returns).
- Evidence: measured. cProfile of the import of 383 boosted rules over 1,700 features
  (`protocol_import_save.py --part save --d 1700 --n 2000`): `RuleSimple.__init__` 38% (IMP-05), the per-tree
  `predict` 15%, `_interval_variable` 15%, `_interval_name` 6%. The whole import is 0.6% of the replay at d = 20.
- Matters when: the size count of every configuration of the imported learners; milliseconds each.
- Effort / risk: S.
- Verify: `save_rule_classifier` text equal before and after.

Nothing found:
- Compiled: the importers are Python loops over leaves and conditions, run once per import and 0.1-3.5% of a
  replay. The loops that a kernel would fix are the firing's, in `rules.py` (IMP-02 is the alternative from here).
- Parallel: the members of a one-vs-rest model and the trees of an ensemble are independent, each milliseconds;
  not worth a pool, and the benchmark's workers are single-threaded.
- Numerics-changing: none proposed. Noted where a tempting variant would change rounding (IMP-02, IMP-09,
  PROT-01).
- Startup: `sklearn.base` at `:38` is 88% of the import of this module chain and is needed for the base classes;
  `rule_adapters` is already imported lazily (`:1284`), `ferl_deep` too (`:1005`), `sklearn.tree` inside
  `fit_surrogate` (`:1345`).
- Checked and not a finding: converting imports to sparse rules for speed on narrow data (slower, IMP-05); a
  NumPy boolean kernel for crisp rules (no gain on narrow data, IMP-02); `complexity()` and
  `rule_condition_arrays` (0.1-0.4% of a replay at d = 20); `_union_rule_base` and `_given_mixture` (`rule_keys`
  builds R tuples of d codes for dense rules, part of IMP-05).

## ex_fuzzy/rule_adapters.py (453 lines)

Checked: all six categories. Read in full: the whole file.

Hot paths: none per sample. Every function runs once per import, over the source's rules and their tests, and
ends in `rule_import.additive_rule_classifier` or `rule_base_from_intervals`. In the replays the whole import is
1.4% (RuleFit, 57 rules), 1.5% (FIGS, 32 rules) and 3.5% (boosted rules, 36 rules) of the replay
(`bgpy profiles/protocol_replay.py --model rulefit|figs|boosted --n 5000 --d 20 --fit-n 1500 --profile 0`). The
imported models then cost what PROT-01, PROT-04, PROT-05 and IMP-01, IMP-02, IMP-04 describe. (In the same replay
the source RuleFit's own `predict`, called by the benchmark for the agreement, is 40% of the replay: imodels'
code, not this file's.)

### ADAPT-01: per-test and per-condition overheads of the importers
- Where: `rule_adapters.py:52-54` `_below` (`np.nextafter` on a Python float, per strict or inclusive bound);
  `:372-384` `_bin_interval` (per condition: `list(transformer.bins_[feature])`, `bins.index(label)`,
  `np.asarray(thresholds[feature])`); `:255-270` `_figs_leaves` (a dict copy per node).
- Now: O(tests) NumPy scalar calls for imodels rule sets; O(conditions x bins) list work for RIPPER and IREP;
  O(nodes x depth) for FIGS.
- Change: `math.nextafter(value, -math.inf)`; cache the bins and cuts of each feature for the length of one
  import.
- Class: bit-identical (`math.nextafter` and `np.nextafter` return the same float64; the cached lists are the
  same lists).
- Evidence: code reading only for the saving; measured that the imports are 1.4-3.5% of a replay.
- Matters when: the size count of every configuration of RuleFit, FIGS, boosted rules, HSTree and RIPPER;
  microseconds to milliseconds each.
- Effort / risk: S.
- Verify: `save_rule_classifier` text of each import equal before and after.

Nothing found:
- Exact algorithmic and caching, beyond ADAPT-01: each importer makes one pass over the source's rules; the
  intervals are merged per feature as they are read (`conjunction`, `:78-90`); nothing is computed twice within an
  import. The rule form itself is rebuilt on each `as_rule_classifier` call (IMP-07), per member for one-vs-rest
  models (`benchmark_tabarena.py:713`).
- Compiled: no loop over samples or over rules x samples.
- Parallel: nothing independent and heavy; the members of a one-vs-rest import are milliseconds each.
- Numerics-changing: none; the adapters only move bounds to the next float (`_below`), which is exact by design.
- Startup: the module imports NumPy, `rule_import` and `rules` only; imodels and wittgenstein are never imported
  (the models are read by attribute), and `rule_import` imports this module lazily.
